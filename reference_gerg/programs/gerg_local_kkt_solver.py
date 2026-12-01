"""Finite-positive-tau MAGE equilibrium in local dual coordinates.

The hard envelope supplies only an initial point and active-set guess. All
reported concentrations, pressures, labels and KKT residuals use the smooth
generating potentials.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, minimize, root
from gerg_hard_pressure_dual import HardPressureDual, solve_hard

R = 8.31446261815324
T = 320.0
COMPOSITION_TOL = 1e-10
PRESSURE_TOL = 1e-3


def hierarchical_state(plane,c,inner_tau,group_offset,outer_tau,offset):
    """Two-level positive LSE and its exact isothermal derivatives."""
    n=len(inner_tau);local=plane.reshape(n,2);cc=c.reshape(n,2,3)
    top=local.max(axis=1);e=np.exp((local-top[:,None])/inner_tau[:,None]);w=e/e.sum(axis=1,keepdims=True)
    phi=top+inner_tau*(np.log(e.sum(axis=1))-np.log(2.))+group_offset
    mean=np.einsum('nm,nmd->nd',w,cc);centered=cc-mean[:,None]
    local_H=np.einsum('nm,nmi,nmj->nij',w,centered,centered)/inner_tau[:,None,None]
    maximum=phi.max();exponent=np.exp((phi-maximum)/outer_tau);prob=exponent/exponent.sum()
    result_phi=maximum+outer_tau*(np.log(exponent.sum())-np.log(n))+offset
    result_c=prob@mean;delta=mean-result_c
    result_H=np.einsum('n,nij->ij',prob,local_H)+(delta.T*prob)@delta/outer_tau
    return {'phi':result_phi,'c':result_c,'H':result_H,'weights':(prob[:,None]*w).ravel()}


def pure_pressure_root(evaluate, phase, pbar, z, coordinate_scale, start):
    """Resolve pressure first, then solve the two composition coordinates.

    On Phi=P the composition Jacobian is U.T H U/rho, where
    U[:,i]=e_i-x_i*1. This removes the large pressure-normal eigenvalue
    before solving a nearly flat homogeneous composition problem.
    """
    calls=0
    def at_pressure(v):
        nonlocal calls
        v=v.copy()
        for _ in range(80):
            state=evaluate(v)[phase];calls+=1
            error=state['phi']-pbar
            if abs(error)*R*T<PRESSURE_TOL*.05:return v,state
            step=np.clip(-error/state['c'].sum(),-.1,.1)
            v+=step/coordinate_scale
        return v,state
    value,state=at_pressure(start)
    for _ in range(150):
        c=state['c'];rho=c.sum();x=c/rho
        residual=x[:2]-z[:2]
        if np.max(np.abs(x-z))<=COMPOSITION_TOL*.5:return value,calls
        U=np.eye(3)[:,:2]-np.ones((3,1))*x[None,:2]
        J=U.T@state['H']@U/rho
        step=np.linalg.lstsq(J,-residual,rcond=1e-15)[0]
        if not np.all(np.isfinite(step)):break
        # Scale before the matrix product: an almost flat inactive chart
        # can otherwise overflow while forming a step that is clipped next.
        step/=max(1.,float(np.max(np.abs(step))))
        step/=max(1.,np.max(np.abs(U@step))/.1)
        norm=float(residual@residual);accepted=False
        for rate in 2.**-np.arange(30):
            new_value,new_state=at_pressure(value+rate*(U@step)/coordinate_scale)
            nx=new_state['c']/new_state['c'].sum();rr=nx[:2]-z[:2]
            if float(rr@rr)<norm or np.max(np.abs(nx-z))<=COMPOSITION_TOL*.5:
                value,state=new_value,new_state;accepted=True;break
        if not accepted:break
    return value,calls


def coexistence_start(evaluate,pbar,coordinate_scale,left,right):
    """Bracket smooth competition between the two homogeneous inverses."""
    calls=0
    def on_boundary(t):
        nonlocal calls
        v=(1-t)*left+t*right
        for _ in range(80):
            states=evaluate(v);calls+=1
            phi=np.array([s['phi'] for s in states]);k=int(np.argmax(phi))
            error=phi[k]-pbar
            if abs(error)*R*T<PRESSURE_TOL*.05:break
            v=v+np.clip(-error/states[k]['c'].sum(),-.1,.1)/coordinate_scale
        return v,states,(states[0]['phi']-states[1]['phi'])*R*T
    a=on_boundary(0.);b=on_boundary(1.)
    if a[2]*b[2]>0:return None
    lo,hi=0.,1.
    for _ in range(65):
        t=.5*(lo+hi);mid=on_boundary(t)
        if abs(mid[2])<PRESSURE_TOL*.1:return mid[0],mid[1],calls
        if mid[2]*a[2]>0:lo=t;a=mid
        else:hi=t;b=mid
    return mid[0],mid[1],calls


def two_pressure_root(evaluate,pbar,z,coordinate_scale,start,saturation):
    """Newton on the smooth coexistence curve with pressure eliminated."""
    calls=0
    def project(v):
        nonlocal calls
        v=v.copy()
        for _ in range(50):
            states=evaluate(v);calls+=1
            error=np.array([s['phi']-pbar for s in states])
            if np.max(np.abs(error))*R*T<PRESSURE_TOL*.05:return v,states
            C=np.array([s['c'] for s in states])
            step=np.linalg.lstsq(C,-error,rcond=1e-15)[0]
            step/=max(1.,np.max(np.abs(step))/.1)
            norm=float(error@error);accepted=False
            for rate in 2.**-np.arange(20):
                ns=evaluate(v+rate*step/coordinate_scale);calls+=1
                ee=np.array([s['phi']-pbar for s in ns])
                if float(ee@ee)<norm:
                    v+=rate*step/coordinate_scale;accepted=True;break
            if not accepted:break
        return v,states
    v,states=project(start);sat=float(np.clip(saturation,0.,1.))
    for _ in range(150):
        c0,c1=[s['c'] for s in states];c=(1-sat)*c0+sat*c1;rho=c.sum();x=c/rho
        residual=x[:2]-z[:2]
        if np.max(np.abs(x-z))<=COMPOSITION_TOL*.5:return v,sat,calls
        tangent=np.cross(c0,c1);length=np.linalg.norm(tangent)
        if length<1e-20:break
        tangent/=length
        H=(1-sat)*states[0]['H']+sat*states[1]['H']
        dc=H@tangent;ds=c1-c0
        J=np.column_stack([(dc-x*dc.sum())[:2]/rho,(ds-x*ds.sum())[:2]/rho])
        col=np.maximum(np.linalg.norm(J,axis=0),1e-30)
        step=np.linalg.lstsq(J/col[None,:],-residual,rcond=1e-15)[0]/col
        step/=max(1.,abs(step[0])/.1,abs(step[1])/.25)
        norm=float(residual@residual);accepted=False
        for rate in 2.**-np.arange(25):
            nsat=sat+rate*step[1]
            nv,ns=project(v+rate*step[0]*tangent/coordinate_scale)
            nc=(1-nsat)*ns[0]['c']+nsat*ns[1]['c'];nx=nc/nc.sum();rr=nx[:2]-z[:2]
            if float(rr@rr)<norm:
                v,states,sat=nv,ns,nsat;accepted=True;break
        if not accepted:break
    return v,sat,calls


class LocalMAGE:
    def __init__(self, data, tau=None):
        self.data = data
        self.phases = ('liquid', 'vapor')
        self.branches = []
        for phase in self.phases:
            weights = np.asarray(data.get(f'{phase}_support_weights',
                                         np.ones(len(data[f'{phase}_phi']))), float)
            if np.any(weights <= 0):
                raise ValueError('Every quadrature weight must be positive')
            branch = {k: np.asarray(data[f'{phase}_{k}'], float) for k in ('eta', 'q', 'phi')}
            branch['logw'] = np.log(weights / weights.sum())
            branch['tau'] = float(tau if tau is not None else data.get(f'tau_{phase}', data['tau']))
            if branch['tau'] <= 0:
                raise ValueError('The final smooth model requires positive tau')
            branch['offset'] = float(data.get(f'{phase}_offset', data.get('shared_offset', 0.)))
            branch['baseline']=np.asarray(data.get(f'analytic_baseline_coefficients_{phase}',np.zeros(3)),float)
            if np.any(branch['baseline']<0):raise ValueError('Analytic convex baseline must be nonnegative')
            branch['residual_q']=branch['q'].copy()
            baseline_c=np.exp(branch['eta'][:,1:])*branch['baseline']
            branch['residual_q'][:,1:]-=baseline_c
            branch['residual_phi']=branch['phi']-baseline_c.sum(axis=1)
            branch['inner_tau']=data.get(f'{phase}_group_tau')
            branch['group_offset']=data.get(f'{phase}_group_offset')
            self.branches.append(branch)
        self.counts = [len(b['phi']) for b in self.branches]
        self.hard_solver = HardPressureDual(data)

    def solve(self, pressure, z, _hard=None):
        hard = self.hard_solver.solve(pressure, z) if _hard is None else _hard
        if not hard['success']:
            raise RuntimeError('Hard-envelope initialization failed')
        anchor = hard['eta'].copy()
        base = [b['residual_phi'] + np.einsum('nd,nd->n', b['residual_q'], anchor[None, :] - b['eta'])
                for b in self.branches]
        tau = min(b['tau'] for b in self.branches)
        all_c = np.vstack([b['q'][:, 1:] for b in self.branches])
        coordinate_scale = tau / np.maximum(all_c.std(axis=0), 100.)
        pbar = pressure / (R*T)
        # Match the hard KKT subgradient by softmax probabilities. Zero-volume
        # binding planes are moved into the interior, avoiding a singular
        # initial Hessian at an arbitrary vertex of an optimal hard face.
        rows, rhs = [], []
        start = 0
        for b, values, count in zip(self.branches, base, self.counts):
            volume = hard['volume'][start:start+count]
            phase_volume = volume.sum()
            target = volume / phase_volume if phase_volume > 0 else np.zeros(count)
            binding = np.flatnonzero(np.abs(values-pbar) < 1e-5)
            for j in binding:
                log_target = np.log(max(target[j], 1e-14)) if phase_volume > 0 else -32.
                rows.append(b['q'][j, 1:]*coordinate_scale)
                rhs.append(pbar-values[j]+b['tau']*(log_target-b['logw'][j])-b['offset'])
            start += count
        guess = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0] if rows else np.zeros(3)
        if any(np.any(b['baseline']) or b['inner_tau'] is not None for b in self.branches):guess=np.zeros(3)
        cache = {}

        def evaluate(v):
            if 'v' in cache and np.array_equal(v, cache['v']):
                return cache['states']
            displacement = coordinate_scale*v
            states = []
            for b, values in zip(self.branches, base):
                slopes=b['residual_q'][:,1:]
                logits = values + slopes@displacement
                if b['inner_tau'] is not None:
                    if np.any(b['baseline']):raise ValueError('Combining experimental representations is unsupported')
                    states.append(hierarchical_state(logits,slopes,b['inner_tau'],b['group_offset'],b['tau'],b['offset']))
                    continue
                maximum = logits.max()
                relative = (logits-maximum)/b['tau'] + b['logw']
                shift = relative.max()
                exponential = np.exp(relative-shift)
                weights = exponential/exponential.sum()
                phi = maximum+b['tau']*(shift+np.log(exponential.sum()))+b['offset']
                c = weights@slopes
                centered = slopes-c
                hessian = ((centered.T*weights)@centered)/b['tau']
                if np.any(b['baseline']):
                    baseline_c=b['baseline']*np.exp(anchor[1:]+displacement)
                    phi+=baseline_c.sum();c+=baseline_c;hessian+=np.diag(baseline_c)
                states.append({'phi':phi, 'c':c, 'H':hessian, 'weights':weights})
            cache.update(v=np.array(v, copy=True), states=states)
            return states

        def physical(v, saturation, active):
            states = evaluate(v)
            concentration = (1-saturation)*states[0]['c']+saturation*states[1]['c']
            composition = concentration/concentration.sum()
            pressures = np.array([s['phi']*R*T for s in states])
            ce = float(np.max(np.abs(composition-z)))
            pe = float(max(abs(pressures[k]-pressure) for k in active))
            feasible = float(max(0., (pressures-pressure).max()))
            return states, ce, pe, feasible

        candidates = []
        pressure_elimination_used=False
        evaluations = 0
        # A valid nonnegative KKT solution is globally optimal because both
        # pressure constraints are convex. Enumerating the three active sets
        # therefore does not introduce a phase classifier.
        phase_moles = hard['phase_moles']
        active_guess = tuple(np.flatnonzero(phase_moles > max(phase_moles.max()*1e-10,1e-14)))
        active_sets = [active_guess] + [a for a in ((0,), (1,), (0,1)) if a != active_guess]
        if bool(self.data.get('shared_homogeneous_supports', False)):
            initial_states = evaluate(guess)
            initial_c = [s['c'] for s in initial_states]
            initial_rho = [c.sum() for c in initial_c]
            near_same_composition = np.max(abs(initial_c[0]/initial_rho[0]-initial_c[1]/initial_rho[1])) < 1e-4
            near_same_density = abs(initial_rho[0]-initial_rho[1])/max(initial_rho) < 1e-4
            if near_same_composition and near_same_density:
                # A shared homogeneous tangent can make the two-pressure
                # Jacobian nearly rank deficient. Test the regular pure KKT
                # witnesses first; every active set and every unchanged
                # physical acceptance tolerance remains available below.
                first = int(initial_states[1]['phi'] > initial_states[0]['phi'])
                active_sets = [(first,), (1-first,), (0, 1)]
        for active in active_sets:
            two = len(active) == 2
            if two:
                phase_volume = np.array([hard['volume'][:self.counts[0]].sum(),hard['volume'][self.counts[0]:].sum()])
                saturation0 = phase_volume[1]/phase_volume.sum()
                initial = np.r_[guess,saturation0]
            else:
                initial = guess.copy()

            def residual(value):
                states = evaluate(value[:3])
                sat = value[3] if two else float(active[0])
                total_c = (1-sat)*states[0]['c']+sat*states[1]['c']
                composition = total_c/total_c.sum()
                return np.r_[(composition[:2]-z[:2])/.02,
                             [(states[k]['phi']-pbar)/tau for k in active]]

            def jacobian(value):
                states = evaluate(value[:3])
                sat = value[3] if two else float(active[0])
                c = (1-sat)*states[0]['c']+sat*states[1]['c']
                dc = ((1-sat)*states[0]['H']+sat*states[1]['H'])*coordinate_scale
                dx = (dc*c.sum()-c[:,None]*dc.sum(axis=0))/c.sum()**2
                if two:
                    ds = states[1]['c']-states[0]['c']
                    xs = (ds*c.sum()-c*ds.sum())/c.sum()**2
                    top = np.column_stack([dx[:2]/.02,xs[:2]/.02])
                    bottom = np.array([np.r_[states[k]['c']*coordinate_scale/tau,0.] for k in active])
                else:
                    top = dx[:2]/.02
                    bottom = np.array([states[k]['c']*coordinate_scale/tau for k in active])
                return np.vstack([top,bottom])

            # Terminate as soon as physical tolerances are satisfied. Continuing
            # along an almost flat single-phase face can destroy feasibility.
            class Closed(Exception):
                pass

            def checked_residual(value):
                nonlocal evaluations
                evaluations += 1
                sat = value[3] if two else float(active[0])
                _, ce, pe, feasibility = physical(value[:3],sat,active)
                if 0 <= sat <= 1 and ce <= COMPOSITION_TOL*.5 and pe <= PRESSURE_TOL*.5 and feasibility <= PRESSURE_TOL*.5:
                    error = Closed()
                    error.value = value.copy()
                    raise error
                return residual(value)

            try:
                optimized = least_squares(checked_residual,initial,jac=jacobian,
                                          max_nfev=400,xtol=1e-13,ftol=1e-13,gtol=1e-13)
                value = optimized.x
            except Closed as stopped:
                value = stopped.value
            sat = float(value[3]) if two else float(active[0])
            states, ce, pe, feasibility = physical(value[:3],sat,active)
            admissible = 0 <= sat <= 1 and ce <= COMPOSITION_TOL and pe <= PRESSURE_TOL and feasibility <= PRESSURE_TOL
            if not admissible:
                # Least-squares gradient termination can leave a finite
                # composition residual on an almost flat critical chart.
                # A root solve uses the same analytic MAGE Jacobian and
                # physical stopping test, without changing tolerances.
                try:
                    polished=root(checked_residual,value,jac=jacobian,method='hybr',
                                  options={'xtol':1e-11,'maxfev':1000,'factor':1.})
                    polished_value=polished.x
                except Closed as stopped:
                    polished_value=stopped.value
                if np.all(np.isfinite(polished_value)):
                    polished_sat=float(polished_value[3]) if two else float(active[0])
                    _,pce,ppe,pfeas=physical(polished_value[:3],polished_sat,active)
                    if 0 <= polished_sat <= 1 and pce <= COMPOSITION_TOL and ppe <= PRESSURE_TOL and pfeas <= PRESSURE_TOL:
                        value=polished_value;sat=polished_sat
                        states,ce,pe,feasibility=physical(value[:3],sat,active);admissible=True
            if not admissible and np.max(np.abs(residual(value)))>1e-12:
                # Scale the square equations by their local sensitivities.
                # Near a dominant plane, composition rows can be orders of
                # magnitude flatter than the pressure row. Their roots and
                # physical acceptance tolerances are unchanged by this scale.
                row_weight=1/np.maximum(np.linalg.norm(jacobian(value),axis=1),1e-20)
                try:
                    scaled=root(lambda x:checked_residual(x)*row_weight,value,
                                jac=lambda x:jacobian(x)*row_weight[:,None],method='hybr',
                                options={'xtol':1e-11,'maxfev':1000,'factor':1.})
                    candidate=scaled.x
                except Closed as stopped:candidate=stopped.value
                if np.all(np.isfinite(candidate)):
                    csat=float(candidate[3]) if two else float(active[0])
                    _,cce,cpe,cfeas=physical(candidate[:3],csat,active)
                    if 0<=csat<=1 and cce<=COMPOSITION_TOL and cpe<=PRESSURE_TOL and cfeas<=PRESSURE_TOL:
                        value=candidate;sat=csat;admissible=True
                        states,ce,pe,feasibility=physical(value[:3],sat,active)
            if not admissible and not two:
                candidate,ncalls=pure_pressure_root(evaluate,active[0],pbar,z,coordinate_scale,value)
                evaluations+=ncalls
                _,cce,cpe,cfeas=physical(candidate,sat,active)
                if cce<=COMPOSITION_TOL and cpe<=PRESSURE_TOL:
                    value=candidate
                    states,ce,pe,feasibility=physical(value,sat,active)
                if cce<=COMPOSITION_TOL and cpe<=PRESSURE_TOL and cfeas<=PRESSURE_TOL:
                    value=candidate;sat=float(active[0]);admissible=True
                    pressure_elimination_used=True
                    states,ce,pe,feasibility=physical(value,sat,active)
            if not admissible and two:
                candidate,csat,ncalls=two_pressure_root(evaluate,pbar,z,coordinate_scale,value[:3],sat)
                evaluations+=ncalls
                _,cce,cpe,cfeas=physical(candidate,csat,active)
                if 0<=csat<=1 and cce<=COMPOSITION_TOL and cpe<=PRESSURE_TOL and cfeas<=PRESSURE_TOL:
                    value=np.r_[candidate,csat];sat=csat;admissible=True
                    pressure_elimination_used=True
                    states,ce,pe,feasibility=physical(value[:3],sat,active)
            score = max(ce/COMPOSITION_TOL,pe/PRESSURE_TOL,feasibility/PRESSURE_TOL,0 if 0 <= sat <= 1 else 1e10)
            candidates.append((admissible,score,value[:3].copy(),sat,active))
            if admissible:
                break
        chosen = min(candidates,key=lambda a:(not a[0],a[1]))
        success, _, v, saturation, active = chosen
        states, ce, pe, feasibility = physical(v,saturation,active)
        # If one branch alone already satisfies the same composition,
        # pressure and stability tolerances, it is a valid boundary KKT state.
        if len(active) == 2:
            for k in (0,1):
                c = states[k]['c']
                if (np.max(np.abs(c/c.sum()-z)) <= COMPOSITION_TOL and
                        abs(states[k]['phi']*R*T-pressure) <= PRESSURE_TOL and feasibility <= PRESSURE_TOL):
                    saturation = float(k)
                    active = (k,)
                    states, ce, pe, feasibility = physical(v,saturation,active)
                    break
        # Near an endpoint, re-invert the homogeneous chart before deciding
        # whether its KKT witness is admissible. Testing only the composition
        # at the split root can miss a fully closed pure root by roundoff.
        # The proximity check only avoids unnecessary solves; the unchanged
        # pressure, composition and dual tolerances decide admissibility.
        if len(active) == 2:
            for k in (0,1):
                c=states[k]['c']
                if np.max(np.abs(c/c.sum()-z))>1e-6:
                    continue
                pure_v,calls=pure_pressure_root(evaluate,k,pbar,z,coordinate_scale,v)
                evaluations+=calls
                pure_states,pce,ppe,pfeas=physical(pure_v,float(k),(k,))
                if pce<=COMPOSITION_TOL and ppe<=PRESSURE_TOL and pfeas<=PRESSURE_TOL:
                    v=pure_v;saturation=float(k);active=(k,)
                    states,ce,pe,feasibility=pure_states,pce,ppe,pfeas
                    pressure_elimination_used=True
                    success=True
                    break
        c0,c1 = [s['c'] for s in states]
        x,y = c0/c0.sum(),c1/c1.sum()
        total_c = (1-saturation)*c0+saturation*c1
        beta = saturation*c1.sum()/total_c.sum()
        separation = float(np.max(np.abs(x-y)))
        density_separation = float(abs(c0.sum()-c1.sum())/max(c0.sum(),c1.sum()))
        phase = 'two-phase' if len(active)==2 else 'single-phase'
        if separation < 1e-4 and density_separation < 1e-4:
            phase = 'single-phase'
        pressures = [s['phi']*R*T for s in states]
        eta = anchor.copy()
        eta[1:] += coordinate_scale*v
        pressure_mix = (1-saturation)*pressures[0]+saturation*pressures[1]
        result = {'eta':eta,'dual_anchor':anchor,'dual_displacement':coordinate_scale*v,
                'class':phase,'branch':'two-phase' if phase=='two-phase' else ('liquid' if saturation<.5 else 'vapor'),
                'success':bool(success),'beta':float(beta),'saturation':float(saturation),'x':x,'y':y,
                'z':total_c/total_c.sum(),'c_liquid':c0,'c_vapor':c1,'p_liquid':pressures[0],'p_vapor':pressures[1],
                'composition_closure_error':ce,'pressure_closure_error_Pa':float(abs(pressure_mix-pressure)),
                'branch_pressure_gap_Pa':float(pressures[1]-pressures[0]),'dual_feasibility_Pa':feasibility,
                'active_pressure_error_Pa':pe,'phase_composition_separation':separation,
                'phase_density_relative_separation':density_separation,'scaled_residual':float(max(ce/.02,pe/2e5)),
                'nfev':evaluations,'dimensionless_molar_gibbs':float(eta[1:]@z),
                'pressure_elimination_used':pressure_elimination_used,
                'solution_type':'smooth convex MAGE pressure dual in local coordinates',
                'phase_label_source':'smooth MAGE generating potentials and nonnegative KKT multipliers'}
        if not success and _hard is None:
            pure={a[4][0]:a[2] for a in candidates if len(a[4])==1}
            if len(pure)==2:
                initial=coexistence_start(evaluate,pbar,coordinate_scale,pure[0],pure[1])
                if initial is not None:
                    point,initial_states,ncalls=initial
                    cmat=np.column_stack([s['c'] for s in initial_states])
                    phase_volume=np.maximum(np.linalg.lstsq(cmat,z,rcond=None)[0],1e-16)
                    volumes=np.concatenate([np.full(n,vol/n) for n,vol in zip(self.counts,phase_volume)])
                    moles=np.array([vol*s['c'].sum() for vol,s in zip(phase_volume,initial_states)])
                    start_eta=anchor.copy();start_eta[1:]+=coordinate_scale*point
                    polished=self.solve(pressure,z,_hard={**hard,'eta':start_eta,'volume':volumes,'phase_moles':moles})
                    if polished['success']:
                        polished['nfev']+=ncalls
                        return polished
            # Degenerate hard optimal faces have multiple valid vertices.
            # Retry an independent cold LP basis when the warm basis gives
            # a poorly conditioned smooth starting point.
            fallback = self.solve(pressure,z,_hard=solve_hard(pressure,z,self.data))
            if fallback['success']:
                return fallback
            global_scale=np.maximum(np.vstack([b['eta'][:,1:] for b in self.branches]).std(axis=0),.05)
            ratio=global_scale/coordinate_scale
            def feasible(w):
                return np.array([(pressure-R*T*s['phi'])/2e5 for s in evaluate(ratio*w)])
            def feasible_jac(w):
                return np.array([-R*T*s['c']*global_scale/2e5 for s in evaluate(ratio*w)])
            convex=minimize(lambda w:-z@(global_scale*w),np.zeros(3),jac=lambda w:-z*global_scale,
                            constraints={'type':'ineq','fun':feasible,'jac':feasible_jac},method='SLSQP',
                            options={'ftol':2e-12,'maxiter':300})
            global_eta=anchor.copy();global_eta[1:]+=global_scale*convex.x
            refined=self.solve(pressure,z,_hard={**hard,'eta':global_eta})
            if refined['success']:
                return refined
        return result
