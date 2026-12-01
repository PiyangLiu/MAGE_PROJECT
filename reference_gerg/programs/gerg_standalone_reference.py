"""Offline GERG reference adapter. Component order: CO2, CH4, n-butane."""
from pathlib import Path
import sys
import numpy as np

R=8.31446261815324
T=320.
COMPONENTS=('CO2','CH4','nC4')


def stable_tangent(teacher,concentration,temperature=T):
    """Exact native TV plane and its local thermodynamic stability eigenvalue."""
    c=np.asarray(concentration,float)
    result=teacher.model.chemical_potential_tv(temperature,1.,c,dmudn=True)
    mu=np.asarray(result[0]);derivative=np.asarray(result[-1])/(R*temperature)
    eigen=float(np.linalg.eigvalsh(.5*(derivative+derivative.T)).min())
    pressure=float(teacher.model.pressure_tv(temperature,1.,c)[0])
    energy=float(teacher.model.internal_energy_tv(temperature,1.,c)[0])
    return {'eta':np.r_[-1/(R*temperature),mu/(R*temperature)],
            'phi':pressure/(R*temperature),'q':np.r_[energy,c]},eigen


class GERGTeacher:
    def __init__(self):
        from thermopack.multiparameter import multiparam
        self.model=multiparam('CO2,C1,NC4','GERG2008')

    @staticmethod
    def first(value):
        return value[0] if isinstance(value,tuple) else value

    def state(self,temperature,pressure,composition,phase):
        x=np.asarray(composition,float);x=x/x.sum()
        flag=self.model.LIQPH if phase=='liquid' else self.model.VAPPH
        v=float(self.model.specific_volume(float(temperature),float(pressure),x,flag)[0])
        mu=np.asarray(self.first(self.model.chemical_potential_tv(float(temperature),v,x)),float)
        u=float(self.first(self.model.internal_energy_tv(float(temperature),v,x)))
        return {'eta':np.r_[-1/(R*temperature),mu/(R*temperature)],'phi':pressure/(R*temperature),
                'q':np.r_[u/v,x/v],'c':x/v,'x':x,'P':pressure,'T':temperature}

    def flash(self,temperature,pressure,z):
        result=self.model.two_phase_tpflash(float(temperature),float(pressure),np.asarray(z,float))
        return {'phase':{0:'two-phase',1:'liquid',2:'vapor',4:'single'}.get(int(result.phase),str(result.phase)),
                'phase_id':int(result.phase),'x':np.asarray(result.x,float),'y':np.asarray(result.y,float),'beta':float(result.betaV)}

    def reference(self,pressure,z):
        flash=self.flash(T,pressure,z)
        if flash['phase']=='two-phase':
            liquid=self.state(T,pressure,flash['x'],'liquid');vapor=self.state(T,pressure,flash['y'],'vapor')
            return {'class':'two-phase','phase_id':flash['phase_id'],'x':flash['x'],'y':flash['y'],'beta':flash['beta'],
                    'eta':.5*(liquid['eta']+vapor['eta'])}
        return {'class':'single-phase','phase_id':flash['phase_id'],'x':z.copy(),'y':z.copy(),'beta':np.nan,
                'eta':self.state(T,pressure,z,'liquid')['eta']}
