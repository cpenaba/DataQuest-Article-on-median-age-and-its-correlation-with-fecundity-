# Verifica que gibbs() recupera parámetros conocidos (datos sintéticos)
import numpy as np, bayes_motor as bm
rng=np.random.default_rng(1)
n_g,per=40,10
n=n_g*per
pais=np.repeat(np.arange(n_g),per)
x=rng.normal(size=n)
a=rng.normal(0,0.5,n_g)           # tau = 0.5
sig=np.where(x>0,0.3,0.1)         # dos grupos de varianza
y=1.0+2.0*x+a[pais]+rng.normal(0,sig)
grupo=(x>0).astype(int)
X=np.column_stack([np.ones(n),x,np.eye(n_g)[pais]])
bloque=np.array([-1,-1]+[0]*n_g)
cad=[bm.gibbs(y,X,bloque,grupo,n_iter=1500,burn=500,thin=2,semilla=s) for s in (1,2)]
j=bm.juntar(cad)
print("intercepto",j["theta"][:,0].mean().round(3),"(1.0) pendiente",j["theta"][:,1].mean().round(3),"(2.0)")
print("tau",np.sqrt(j["tau2"][:,0]).mean().round(3),"(~0.5) sigma g0,g1",np.sqrt(j["sig2"]).mean(0).round(3),"(0.1, 0.3)")
print("rhat",[round(bm.rhat(cad,'theta',c),3) for c in (0,1)],round(bm.rhat(cad,'tau2',0),3))
# t de Student: outliers deben bajar su peso
y2=y.copy();y2[5]+=8
c=bm.gibbs(y2,X,bloque,grupo,nu=4,n_iter=1500,burn=500,semilla=3,guardar_pesos=True)
print("peso medio outlier",c["w_medio"][5].round(3),"vs mediana resto",np.median(np.delete(c["w_medio"],5)).round(3))
# CRPS: caso conocido N(0,1) vs obs 0 -> 2*(phi(0)) -... = (sqrt2-1)/sqrt(pi)=0.2337
m=rng.normal(size=(4000,1));print("crps",bm.crps(m,np.array([0.0])).round(3),"(0.234)")
