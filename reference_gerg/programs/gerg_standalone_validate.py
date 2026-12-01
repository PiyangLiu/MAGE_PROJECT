"""Reproduce the complete random validation using only the supplied package."""
from __future__ import annotations
import argparse,datetime,hashlib,io,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from gerg_local_kkt_solver import LocalMAGE,COMPOSITION_TOL,PRESSURE_TOL

ROOT=Path(__file__).resolve().parents[1]
COMPONENTS=('CO2','CH4','nC4')


def independent_witness(data,result,pressure,z):
    """Recompute physical KKT residuals directly from the saved affine planes."""
    means=[];potentials=[]
    for phase in ('liquid','vapor'):
        tau=float(data.get('tau_'+phase,data['tau']));q=data[phase+'_q']
        planes=data[phase+'_phi']+np.einsum('nd,nd->n',q,result['eta']-data[phase+'_eta'])
        top=planes.max();w=data[phase+'_support_weights'];w=w/w.sum()
        e=np.exp((planes-top)/tau)*w;probability=e/e.sum()
        means.append(probability@q[:,1:])
        potentials.append((top+tau*np.log(e.sum())+float(data.get(phase+'_offset',data.get('shared_offset',0.))))*8.31446261815324*320.)
    sat=float(result['saturation']);mix=(1-sat)*means[0]+sat*means[1]
    active=[0,1] if 0<sat<1 else [int(sat)]
    return {'independent_composition_closure_max':float(max(abs(mix/mix.sum()-z))),
            'independent_pressure_closure_Pa':float(abs((1-sat)*potentials[0]+sat*potentials[1]-pressure)),
            'independent_active_pressure_error_Pa':float(max(abs(potentials[k]-pressure) for k in active)),
            'independent_dual_feasibility_Pa':float(max(0.,max(potentials)-pressure))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT.parent/'models/gerg/online.npz')
    p.add_argument('--states',type=Path,default=ROOT/'data/random.npz')
    p.add_argument('--reference',type=Path,help='Optional archived GERG reference arrays')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--recompute-reference',action='store_true')
    p.add_argument('--validation-role',help='Purpose of this run, including when an existing random dataset is reused')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    model_blob=args.model.read_bytes();state_blob=args.states.read_bytes()
    data=dict(np.load(io.BytesIO(model_blob),allow_pickle=False));states=dict(np.load(io.BytesIO(state_blob),allow_pickle=False))
    model=LocalMAGE(data);pressure=states['pressure_Pa'];composition=states['composition']
    if float(states.get('temperature_K',320.))!=320.:raise ValueError('This frozen model is isothermal at 320 K')
    def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
    record={'model_sha256':hashlib.sha256(model_blob).hexdigest(),
            'states_sha256':hashlib.sha256(state_blob).hexdigest(),
            'validation_program_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'state_count':len(pressure),'prediction_started_UTC':utc(),
            'reference_recomputed':args.recompute_reference or args.reference is None,
            'data_role':args.validation_role or str(states.get('data_role','not recorded'))}
    def save_record():
        (args.output/'execution_record.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    save_record()
    start=time.time();predictions=[]
    for i,(pressure_value,z) in enumerate(zip(pressure,composition)):
        predictions.append(model.solve(float(pressure_value),z))
        if (i+1)%500==0:print(json.dumps({'predicted':i+1}),flush=True)
    prediction_time=time.time()-start
    np.savez_compressed(args.output/'mage_predictions.npz',**{k:np.array([r[k] for r in predictions]) for k in predictions[0]})
    record.update(predictions_saved_UTC=utc(),prediction_sha256=hashlib.sha256((args.output/'mage_predictions.npz').read_bytes()).hexdigest())
    save_record()
    # Reference data are accessed only after every MAGE prediction is saved.
    record['reference_access_started_UTC']=utc();save_record()
    if args.recompute_reference or args.reference is None:
        from gerg_standalone_reference import GERGTeacher
        teacher=GERGTeacher();references=[teacher.reference(float(p),z) for p,z in zip(pressure,composition)]
        ref={k:np.array([r[k] for r in references]) for k in references[0]}
        np.savez_compressed(args.output/'reference_recomputed.npz',**ref)
    else:
        ref=dict(np.load(args.reference,allow_pickle=False))
    reference_path=args.output/'reference_recomputed.npz' if args.recompute_reference else args.reference
    record.update(reference_available_UTC=utc(),reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
    save_record()
    if len(ref['class'])!=len(predictions):raise ValueError('Reference length differs from the full input dataset')
    rows=[]
    for i,r in enumerate(predictions):
        two=ref['class'][i]=='two-phase'
        audit=independent_witness(data,r,float(pressure[i]),composition[i])
        strict=bool(r['success'] and r['composition_closure_error']<=COMPOSITION_TOL and
                    r['pressure_closure_error_Pa']<=PRESSURE_TOL and r['dual_feasibility_Pa']<=PRESSURE_TOL and
                    r['active_pressure_error_Pa']<=PRESSURE_TOL and
                    audit['independent_composition_closure_max']<=COMPOSITION_TOL and
                    audit['independent_pressure_closure_Pa']<=PRESSURE_TOL and
                    audit['independent_active_pressure_error_Pa']<=PRESSURE_TOL and
                    audit['independent_dual_feasibility_Pa']<=PRESSURE_TOL and
                    0<=r['saturation']<=1)
        row={'state_index':i,'temperature_K':320.,'pressure_Pa':float(pressure[i]),
             'reference_class':str(ref['class'][i]),'reference_phase_id':int(ref['phase_id'][i]),'mage_class':r['class'],
             'phase_match':str(ref['class'][i])==r['class'],'mage_strict_closure':strict,
             'reference_beta':float(ref['beta'][i]),'mage_beta':r['beta'],
             'beta_absolute_error':abs(ref['beta'][i]-r['beta']) if two else np.nan,
             'composition_closure_max':r['composition_closure_error'],'pressure_closure_Pa':r['pressure_closure_error_Pa'],
             'active_pressure_error_Pa':r['active_pressure_error_Pa'],'dual_feasibility_Pa':r['dual_feasibility_Pa'],
             'phase_composition_separation':r['phase_composition_separation'],
             'phase_density_relative_separation':r['phase_density_relative_separation'],'residual_evaluations':r['nfev']}
        row.update(audit)
        for j,component in enumerate(COMPONENTS):
            row[f'z_{component}']=float(composition[i,j])
            for phase,key in [('liquid','x'),('vapor','y')]:
                row[f'reference_{phase}_{component}']=float(ref[key][i,j])
                row[f'mage_{phase}_{component}']=float(r[key][j])
                row[f'{phase}_absolute_error_{component}']=abs(ref[key][i,j]-r[key][j]) if two else np.nan
        rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(args.output/'pointwise_results.csv',index=False)
    frame[~frame.phase_match].to_csv(args.output/'phase_mismatches.csv',index=False)
    frame[~frame.mage_strict_closure].to_csv(args.output/'closure_failures.csv',index=False)
    summary={'state_count':len(rows),'total_support_count':sum(model.counts),'support_count_by_branch':model.counts,
             'component_order':list(COMPONENTS),'phase_match_count':int(frame.phase_match.sum()),
             'phase_agreement':float(frame.phase_match.mean()),'phase_mismatch_count':int((~frame.phase_match).sum()),
             'strict_MAGE_KKT_closure_count':int(frame.mage_strict_closure.sum()),
             'phase_match_and_strict_closure_count':int((frame.phase_match&frame.mage_strict_closure).sum()),
             'composition_closure_max':float(frame.composition_closure_max.max()),
             'independent_composition_closure_max':float(frame.independent_composition_closure_max.max()),
             'independent_pressure_closure_max_Pa':float(frame.independent_pressure_closure_Pa.max()),
             'independent_active_pressure_error_max_Pa':float(frame.independent_active_pressure_error_Pa.max()),
             'independent_dual_feasibility_max_Pa':float(frame.independent_dual_feasibility_Pa.max()),
             'pressure_closure_max_Pa':float(frame.pressure_closure_Pa.max()),'dual_feasibility_max_Pa':float(frame.dual_feasibility_Pa.max()),
             'composition_tolerance':COMPOSITION_TOL,'pressure_tolerance_Pa':PRESSURE_TOL,
             'two_phase_beta_MAE':float(frame.beta_absolute_error.mean()),
             'two_phase_beta_max_absolute_error':float(frame.beta_absolute_error.max()),
             'reference_two_phase_count':int((frame.reference_class=='two-phase').sum()),
             'phase_composition_MAE':{phase:{component:float(frame[f'{phase}_absolute_error_{component}'].mean()) for component in COMPONENTS} for phase in ('liquid','vapor')},
             'phase_composition_max_absolute_error':{phase:{component:float(frame[f'{phase}_absolute_error_{component}'].max()) for component in COMPONENTS} for phase in ('liquid','vapor')},
             'tau_by_branch':[b['tau'] for b in model.branches],'shared_additive_offset':float(data.get('shared_offset',0.)),
             'prediction_time_s':prediction_time,'auxiliary_classifier':False,'reference_used_in_MAGE_solve':False,
             'phase_rule':'smooth MAGE generating potentials and nonnegative KKT multipliers',
             'numerical_coalescence_composition_tolerance':1e-4,'numerical_coalescence_relative_density_tolerance':1e-4,
             'test_sampling':str(states.get('sampling','not recorded in source file')),
             'data_role':args.validation_role or str(states.get('data_role','not recorded in source file')),
             'original_dataset_role':str(states.get('data_role','not recorded in source file')),
             'sample_rejection_count':int(states['sample_rejection_count']) if 'sample_rejection_count' in states else None,
             'model_sha256':hashlib.sha256(model_blob).hexdigest(),'states_sha256':hashlib.sha256(state_blob).hexdigest(),
             'model_unchanged_during_run':args.model.read_bytes()==model_blob,
             'target_100_percent_phase_agreement_met':bool(frame.phase_match.all()),
             'binary_phase_labels':['single-phase','two-phase']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    record.update(validation_finished_UTC=utc(),
                  model_unchanged_during_run=summary['model_unchanged_during_run'],
                  states_unchanged_during_run=args.states.read_bytes()==state_blob,
                  phase_match_count=summary['phase_match_count'],
                  strict_closure_count=summary['strict_MAGE_KKT_closure_count'])
    save_record()
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
