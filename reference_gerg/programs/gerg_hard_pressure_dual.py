"""Diagnose the tau=0 hard-envelope limit of frozen MAGE tangent supports."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


class HardPressureDual:
    """Reuse one HiGHS basis for a frozen support set.

    An extra, fixed pressure variable keeps the matrix constant across states.
    Changing P and z then changes just one column bound and three costs.
    The public linprog implementation below remains an independent fallback.
    """
    def __init__(self,data):
        from scipy.optimize._highspy import _core as high
        from scipy.sparse import csc_matrix
        self.data=data
        self.high=high
        phases=('liquid','vapor')
        self.counts=[len(data[f'{p}_phi']) for p in phases]
        eta=np.vstack([data[f'{p}_eta'][:,1:] for p in phases])
        self.c=np.vstack([data[f'{p}_q'][:,1:] for p in phases])
        target_eta0=-1/(8.31446261815324*320.)
        phi=np.concatenate([data[f'{p}_phi']+data[f'{p}_q'][:,0]*(target_eta0-data[f'{p}_eta'][:,0]) for p in phases])
        self.origin=eta.mean(axis=0);self.scale=np.maximum(eta.std(axis=0),.05)
        self.pressure_scale=3000.
        matrix=csc_matrix(np.column_stack([self.c*self.scale/self.pressure_scale,-np.ones(len(phi))]))
        lp=high.HighsLp();lp.num_col_=4;lp.num_row_=len(phi)
        lp.col_cost_=np.zeros(4);lp.col_lower_=np.r_[np.full(3,-np.inf),0.];lp.col_upper_=np.r_[np.full(3,np.inf),0.]
        lp.row_lower_=np.full(len(phi),-np.inf)
        lp.row_upper_=(-phi-np.einsum('nd,nd->n',self.c,self.origin-eta))/self.pressure_scale
        lp.a_matrix_.format_=high.MatrixFormat.kColwise
        lp.a_matrix_.num_col_=4;lp.a_matrix_.num_row_=len(phi)
        lp.a_matrix_.start_=matrix.indptr;lp.a_matrix_.index_=matrix.indices;lp.a_matrix_.value_=matrix.data
        self.solver=high._Highs()
        for key,value in [('output_flag',False),('presolve','off'),('solver','simplex'),
                          ('primal_feasibility_tolerance',1e-10),('dual_feasibility_tolerance',1e-10)]:
            self.solver.setOptionValue(key,value)
        self.solver.passModel(lp)

    def solve(self,pressure,z):
        p=pressure/(8.31446261815324*320.*self.pressure_scale)
        self.solver.changeColBounds(3,p,p)
        self.solver.changeColsCost(3,np.arange(3,dtype=np.int32),-z*self.scale)
        self.solver.run()
        if self.solver.getModelStatus()!=self.high.HighsModelStatus.kOptimal:
            return solve_hard(pressure,z,self.data)
        solution=self.solver.getSolution()
        nu=self.origin+np.asarray(solution.col_value[:3])*self.scale
        volume=np.maximum(-np.asarray(solution.row_dual)/self.pressure_scale,0.)
        return _state_from_volumes(nu,volume,self.c,self.counts,z)


def _state_from_volumes(nu,volume,c,counts,z):
    molar=volume*c.sum(axis=1)
    phase_moles=np.array([molar[:counts[0]].sum(),molar[counts[0]:].sum()])
    compositions=[];concentrations=[];offset=0
    for count in counts:
        total=(volume[offset:offset+count,None]*c[offset:offset+count]).sum(axis=0)
        compositions.append(total/total.sum() if total.sum()>1e-12 else z.copy())
        concentrations.append(total/max(volume[offset:offset+count].sum(),1e-20));offset+=count
    is_two=bool(np.min(phase_moles)>1e-8)
    if is_two:
        separation=np.max(np.abs(compositions[0]-compositions[1]));density=np.array([v.sum() for v in concentrations])
        if separation<1e-4 and abs(density[0]-density[1])/max(density)<1e-4:is_two=False
    return {'success':True,'class':'two-phase' if is_two else 'single-phase','beta':float(phase_moles[1]/phase_moles.sum()),
            'eta':np.r_[-1/(8.31446261815324*320.),nu],'phase_moles':phase_moles,
            'composition_closure':float(np.max(np.abs(volume@c-z))),'volume':volume,'x':compositions[0],'y':compositions[1],
            'phase_composition_separation':float(np.max(np.abs(compositions[0]-compositions[1])))}


def solve_hard(pressure,z,data):
    phases=('liquid','vapor');counts=[len(data[f'{p}_phi']) for p in phases]
    eta=np.vstack([data[f'{p}_eta'][:,1:] for p in phases]);c=np.vstack([data[f'{p}_q'][:,1:] for p in phases])
    target_eta0=-1/(8.31446261815324*320.)
    phi=np.concatenate([data[f'{p}_phi']+data[f'{p}_q'][:,0]*(target_eta0-data[f'{p}_eta'][:,0]) for p in phases])
    origin=eta.mean(axis=0);scale=np.maximum(eta.std(axis=0),.05);pbar=pressure/(8.31446261815324*320.)
    b=(pbar-phi-np.einsum('nd,nd->n',c,origin-eta))/pbar
    result=linprog(-z*scale,A_ub=c*scale/pbar,b_ub=b,bounds=[(None,None)]*3,method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if not result.success:return {'success':False,'class':'failed'}
    nu=origin+result.x*scale;volume=np.maximum(-result.ineqlin.marginals/pbar,0.)
    molar=volume*c.sum(axis=1);phase_moles=np.array([molar[:counts[0]].sum(),molar[counts[0]:].sum()]);phase_volumes=np.array([volume[:counts[0]].sum(),volume[counts[0]:].sum()])
    compositions=[];concentrations=[];offset=0
    for count in counts:
        total=(volume[offset:offset+count,None]*c[offset:offset+count]).sum(axis=0)
        composition=total/total.sum() if total.sum()>1e-12 else z.copy();compositions.append(composition)
        concentrations.append(total/max(volume[offset:offset+count].sum(),1e-20));offset+=count
    is_two=bool(np.min(phase_moles)>1e-8)
    if is_two:
        separation=np.max(np.abs(compositions[0]-compositions[1]));density=np.array([v.sum() for v in concentrations])
        if separation<1e-4 and abs(density[0]-density[1])/max(density)<1e-4:is_two=False
    return {'success':True,'class':'two-phase' if is_two else 'single-phase','beta':float(phase_moles[1]/phase_moles.sum()),
            'eta':np.r_[-1/(8.31446261815324*320.),nu],'phase_moles':phase_moles,
            'composition_closure':float(np.max(np.abs(volume@c-z))),
            'volume':volume,'x':compositions[0],'y':compositions[1],
            'phase_composition_separation':float(np.max(np.abs(compositions[0]-compositions[1])))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-file',type=Path,required=True);p.add_argument('--state-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=8192)
    args=p.parse_args();model=dict(np.load(args.model_file,allow_pickle=False));data=dict(np.load(args.state_file,allow_pickle=False));rows=[];started=time.time()
    for i,(pressure,z,label) in enumerate(zip(data['pressure_Pa'][:args.count],data['composition'][:args.count],data['label'][:args.count])):
        result=solve_hard(float(pressure),z,model)
        rows.append({'index':i,'match':(result['class']=='two-phase')==bool(label),'success':result['success'],
                     'beta':float(result.get('beta',np.nan)),'composition_closure':float(result.get('composition_closure',np.nan))})
    report={'count':len(rows),'mismatches':sum(not row['match'] for row in rows),'failures':sum(not row['success'] for row in rows),
            'elapsed_s':time.time()-started,'rows':rows,'model':str(args.model_file)}
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
