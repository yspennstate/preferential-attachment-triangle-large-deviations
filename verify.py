#!/usr/bin/env python3
"""Deterministic finite checks for main.tex; not a substitute for its proofs.
Requires numpy, scipy and matplotlib. Run with OMP_NUM_THREADS=1.
Uses bounded exhaustive enumeration, exact rational probabilities and quadrature.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import math
import itertools
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import sys
import numpy as np
import scipy
from scipy.special import betaln, gammaln, logsumexp
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 1780400
rng = np.random.default_rng(SEED)
ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
CHECKS = 0

def check(flag, message):
    global CHECKS
    CHECKS += 1
    if not flag:
        raise AssertionError(message)

def compositions(total, length):
    if length == 1:
        yield (total,)
    else:
        for k in range(total + 1):
            for rest in compositions(total-k, length-1):
                yield (k,) + rest

def rising(x, k):
    out = F(1)
    for j in range(k):
        out *= x+j
    return out

def transition(deg, counts, delta):
    m = sum(counts)
    v = F(math.factorial(m)) / math.prod(math.factorial(c) for c in counts)
    for d, c in zip(deg, counts):
        v *= rising(F(d)+delta, c)
    return v/rising(sum(deg)+len(deg)*delta, m)

def append_graph(g, counts):
    k = len(g)
    return tuple(tuple(row)+(counts[i],) for i, row in enumerate(g)) + (tuple(counts)+(0,),)

def triangles(g):
    return sum(g[i][j]*g[i][k]*g[j][k]
               for i in range(len(g)) for j in range(i+1,len(g)) for k in range(j+1,len(g)))

def degrees(g):
    return tuple(sum(row) for row in g)

def histories(m, n, delta=None):
    seed = ((0,m),(m,0))
    def walk(g, hist, prob):
        if len(g) == n:
            yield g, hist, prob
            return
        deg = degrees(g)
        for counts in compositions(m, len(g)):
            pp = prob if delta is None else prob*transition(deg,counts,delta)
            yield from walk(append_graph(g,counts),hist+(counts,),pp)
    yield from walk(seed,(),F(1))

def log_conf(N,m,delta):
    a=m+delta
    return sum(sum(math.log(2*a+m*k+r)-math.log(2*a+(2*m+delta)*k+r)
                   for r in range(m)) for k in range(N))

def log_max(N,delta):
    a=2+delta
    b=2*a/(4+delta)
    c=(2*a+1)/(4+delta)
    return N*math.log(2/(4+delta)**2)+2*gammaln(N+a)-gammaln(N+b)-gammaln(N+c)+gammaln(b)+gammaln(c)-2*gammaln(a)

def h(p):
    return 0.0 if p in (0,1) else -p*math.log(p)-(1-p)*math.log1p(-p)

def K(q):
    m=len(q)-1
    mu=sum(j*qj for j,qj in enumerate(q))
    return m*h(min(1,max(0,mu/m))) + sum(qj*math.log(qj/math.comb(m,j)) for j,qj in enumerate(q) if qj)

def rate2(x):
    if x < 0 or x > 2: return math.inf
    return 0.0 if x <= 1 else math.log(2)-h(x/2)

def exact_type_log(counts,a):
    N=sum(counts); m=len(counts)-1; s=sum(j*c for j,c in enumerate(counts))
    return (gammaln(N+1)-sum(gammaln(c+1) for c in counts)
            +sum(c*math.log(math.comb(m,j)) for j,c in enumerate(counts))
            +betaln(a+s,a+m*N-s)-betaln(a,a))

def log_cross_mass(N,k,a):
    # Independent expansion of (1-2p(1-p))^(N-k)=(p^2+(1-p)^2)^(N-k).
    L=N-k
    terms=[gammaln(L+1)-gammaln(j+1)-gammaln(L-j+1)
           +betaln(a+k+2*j,a+k+2*(L-j)) for j in range(L+1)]
    return (gammaln(N+1)-gammaln(k+1)-gammaln(N-k+1)
            +k*math.log(2)+logsumexp(terms)-betaln(a,a))

def build_chain(n, triangle_chain):
    g=((0,2),(2,0))
    for t in range(3,n+1):
        c=[0]*len(g)
        if triangle_chain:
            c[t-3]=1; c[t-2]=1
        else: c[t-2]=2
        g=append_graph(g,c)
    return g

print('the full open problem verification: finite checks, numerical convergence diagnostics, and figures')
print('Seed:',SEED,'; OMP_NUM_THREADS:',os.environ['OMP_NUM_THREADS'])
print('Python:',sys.version.split()[0],'; numpy:',np.__version__,'; scipy:',scipy.__version__,'; matplotlib:',matplotlib.__version__)
print('All comparisons below are live computations. Asymptotic observations are labelled DIAGNOSTIC.')

# Exhaustive support, sharp bound, m=2 stability and maximizer uniqueness.
for m,n in [(2,6),(3,5),(4,5)]:
    num=0; largest=0; zero=0; max_events=0
    C=m*(m*m//4)
    for g,hist,prob in histories(m,n):
        num+=1; t=triangles(g); largest=max(largest,t); zero+=t==0
        check(0<=t<=C*(n-2),'global support')
        old=((0,m),(m,0)); inc=[]
        for counts in hist:
            inc.append(sum(counts[i]*counts[j]*old[i][j] for i in range(len(old)) for j in range(i+1,len(old))))
            old=append_graph(old,counts)
        check(sum(inc)==t,'independent triangle increment identity')
        check(max(inc)<=C,'sharp one-step bound')
        if m==2:
            deficit=2*(n-2)-t
            z=sum(2 in c for c in hist)
            doubled=[(i,j) for i in range(n) for j in range(i+1,n) if g[i][j]==2]
            check(z+1==len(doubled),'doubled edge count')
            check(2*z<=deficit,'near maximum doubled births')
            check(sum(x!=2 for x in inc)<=deficit,'near maximum exceptional births')
            support={u for edge in doubled for u in edge}
            check(len(support)<=deficit+2,'near maximum hub support')
            is_seed_split=all(c[0]==c[1]==1 and sum(c[2:])==0 for c in hist)
            check((t==2*(n-2))==is_seed_split,'unique global maximizer')
            for c,dd in zip(hist,inc):
                if dd==2:
                    pair=[j for j,x in enumerate(c) if x]
                    check(tuple(sorted(pair)) in doubled,'maximal increments use doubled edge')
        max_events+= t==C*(n-2)
    check(largest==C*(n-2),'sharp attained maximum')
    check(zero>0,'zero support attained')
    print('PASS exhaustive m=%d n=%d: %d unordered histories, min=0, max=%d, maximizers=%d'%(m,n,num,largest,max_events))

# Algebraic prefix-max lemma independently for all small integer vectors.
for m in range(2,13):
    for a in compositions(m,min(m,5)):
        val=sum(a[j]*max(a[:j]) for j in range(1,len(a)))
        A=max(a)
        check(val<=A*(m-A)<=m*m//4,'prefix-max lemma')
print('PASS prefix-max lemma: all weak compositions m=2..12 into min(m,5) slots')

# Exact rational full-model probabilities, independently sum over graph histories.
for m,n,d in [(2,6,F(-3,2)),(2,6,F(0)),(2,6,F(2)),(3,5,F(-5,2)),(3,5,F(1))]:
    total=F(0); confined=F(0); maximum=F(0); subdist=Counter()
    for g,hist,p in histories(m,n,d):
        total+=p
        if all(sum(c[2:])==0 for c in hist):
            confined+=p
            subdist[tuple(c[0] for c in hist)]+=p
        if triangles(g)==m*(m*m//4)*(n-2): maximum+=p
    a=m+d; N=n-2
    expected_conf=math.prod(rising(2*a+m*k,m)/rising(2*a+(2*m+d)*k,m) for k in range(N))
    check(total==1,'exact total probability')
    check(confined==expected_conf,'exact confinement product')
    for xs,p in subdist.items():
        s=sum(xs)
        expected=F(math.prod(math.comb(m,x) for x in xs))*rising(a,s)*rising(a,m*N-s)/rising(2*a,m*N)
        check(p/confined==expected,'conditional beta mixture exact rational')
    if m==2:
        expected_max=math.prod(2*(a+k)**2/((2*a+(4+d)*k)*(2*a+(4+d)*k+1)) for k in range(N))
        check(maximum==expected_max,'exact maximum product')
        check(abs(float(maximum)-math.exp(log_max(N,float(d))))<1e-12,'maximum gamma identity')
    print('PASS exact rational model m=%d n=%d delta=%s: total=1, confinement=%.12g'%(m,n,d,float(confined)))

# Type law checked by exact rational normalization (independent of graph enumeration).
for m,N,a in [(2,7,F(1,2)),(3,5,F(2)),(4,4,F(3,2))]:
    mass=F(0)
    for cc in compositions(N,m+1):
        s=sum(j*c for j,c in enumerate(cc))
        mult=F(math.factorial(N),math.prod(math.factorial(c) for c in cc))
        p=mult*math.prod(math.comb(m,j)**c for j,c in enumerate(cc))*rising(a,s)*rising(a,m*N-s)/rising(2*a,m*N)
        mass+=p
        check(abs(math.log(float(p))-exact_type_log(cc,float(a)))<1e-11,'type beta formula')
        check(K(np.array(cc)/N)>-1e-12,'type entropy nonnegative')
    check(mass==1,'type law rational normalization')
    print('PASS exact type law m=%d N=%d a=%s'%(m,N,a))

# K vanishes on binomial family, and explicit m=2 variational rate.
for m in range(2,9):
    for p in np.linspace(0,1,41):
        q=np.array([math.comb(m,j)*p**j*(1-p)**(m-j) for j in range(m+1)])
        check(abs(K(q))<2e-12,'zero binomial rate')
        y=sum(m*j*(m-j)*q[j] for j in range(m+1))
        check(abs(y-m*m*(m-1)*p*(1-p))<1e-10,'restricted random-limit mean')
for r in np.linspace(0,1,81):
    values=[K(np.array([s,r,1-r-s])) for s in np.linspace(0,1-r,1001)]
    if r<=0.5:
        p=(1-math.sqrt(1-2*r))/2
        q=np.array([(1-p)**2,r,p*p])
    else: q=np.array([(1-r)/2,r,(1-r)/2])
    check(abs(K(q)-rate2(2*r))<1e-11,'explicit m2 optimizer')
    check(min(values)>=rate2(2*r)-1e-11,'m2 rate grid lower bound')
print('PASS entropy zero set and binomial mean identities; m=2 variational formula and minimizers checked on grids')

# Check posterior conjugacy and its variance bound directly from beta moments.
for N in [1,10,100,1000]:
    for m in [2,3,5]:
        for a in [.1,.5,2,7]:
            for ss in [0,m*N//3,m*N]:
                aa=a+ss; bb=a+m*N-ss
                mean=aa/(aa+bb)
                second=math.exp(betaln(aa+2,bb)-betaln(aa,bb))
                var=aa*bb/((aa+bb)**2*(aa+bb+1))
                check(abs(second-mean*mean-var)<1e-10,'posterior beta second moment')
                check(var<=1/(4*(2*a+m*N+1))+1e-14,'posterior variance bound')
print('PASS posterior beta conjugacy moments and uniform variance bound')
print('DIAGNOSTIC conditioned environment: E[P^2 | cross fraction r] -> (1-r)/2 below r=1/2, else 1/4')
for r in [.25,.75]:
    for N in [100,1000,10000]:
        k=round(r*N); L=N-k; a=2
        logweights=[]; logseconds=[]
        for j in range(L+1):
            aa=a+k+2*j; bb=a+k+2*(L-j)
            lw=gammaln(L+1)-gammaln(j+1)-gammaln(L-j+1)+betaln(aa,bb)
            logweights.append(lw)
            logseconds.append(lw+math.log(aa*(aa+1)/((aa+bb)*(aa+bb+1))))
        second=math.exp(logsumexp(logseconds)-logsumexp(logweights))
        target=(1-r)/2 if r<.5 else .25
        print(' r=%.2f N=%d posterior second moment=%.8f limit=%.8f'%(r,N,second,target))
    check(abs(second-target)<.001,'conditioned environment convergence diagnostic')

# Uniform type estimate: sample boundary and interior type sequences, report
# max error / log(N+1). Bounded diagnostics do not establish uniform asymptotics.
print('DIAGNOSTIC uniform type estimate: max |log probability + N K| / log(N+1)')
for m,a in [(2,.1),(3,2),(5,.5)]:
    for N in [20,200,2000]:
        cs=[]
        for j in range(m+1):
            v=[0]*(m+1); v[j]=N; cs.append(v)
        for j in range(m):
            v=[0]*(m+1); v[j]=1; v[j+1]=N-1; cs.append(v)
        for _ in range(30):
            cs.append(rng.multinomial(N,rng.dirichlet(np.ones(m+1))))
        err=max(abs(exact_type_log(v,a)+N*K(np.array(v)/N)) for v in cs)
        print(' m=%d a=%g N=%d error/log(N+1)=%.6f'%(m,a,N,err/math.log(N+1)))
        check(err/math.log(N+1)<30,'type uniform-error diagnostic')

# Exact m=2 cross-count law vs independent quadrature.
for a in [0.25,1.0,2.0,4.0]:
    N=12
    logs=[log_cross_mass(N,k,a) for k in range(N+1)]
    check(abs(logsumexp(logs))<1e-11,'cross distribution normalized')
    for k in [0,3,6,9,12]:
        # Weighted QUAD handles endpoint singularities when a<1.
        fn=lambda p: math.comb(N,k)*(2*p*(1-p))**k*(1-2*p*(1-p))**(N-k)*math.exp(-betaln(a,a))
        val,err=quad(fn,0,1,weight='alg',wvar=(a-1,a-1),epsabs=1e-12)
        check(abs(math.exp(logs[k])-val)<1e-10,'independent beta quadrature')
    check(abs(logs[-1]-(N*math.log(2)+betaln(a+N,a+N)-betaln(a,a)))<1e-11,'confined maximum beta formula')
print('PASS m=2 cross-count exact sum vs independent beta quadrature, including singular beta densities')

# Asymptotic diagnostics: no finite computation proves an LDP or asymptotic.
print('DIAGNOSTIC confinement -log P(H)/N -> c; max -log P(max)/N -> c+log(2)')
for d in [-1.5,0.0,2.0]:
    c=2*math.log((4+d)/2)
    for N in [100,1000,10000]:
        print(' delta=%4g N=%5d confinement=%.8f (limit %.8f) maximum=%.8f (limit %.8f)'%(d,N,-log_conf(N,2,d)/N,c,-log_max(N,d)/N,c+math.log(2)))
    a=2+d; b=2*a/(4+d); cc=(2*a+1)/(4+d)
    kappa=2*a-b-cc; log_const=gammaln(b)+gammaln(cc)-2*gammaln(a)
    N=10000
    rem=log_max(N,d)-N*math.log(2/(4+d)**2)-kappa*math.log(N)-log_const
    check(abs(rem)<0.003,'maximum polynomial prefactor asymptotic diagnostic')
    print(' DIAGNOSTIC gamma-prefactor log residual at N=10000: %.6g'%rem)
print('DIAGNOSTIC lower restricted endpoint: P(T=0|H)*N^a -> 2^(1-a) Gamma(2a)/Gamma(a)')
for a in [.5,2,4]:
    const=math.exp((1-a)*math.log(2)+gammaln(2*a)-gammaln(a))
    for N in [100,1000,10000]:
        ratio=math.exp(log_cross_mass(N,0,a)+a*math.log(N))/const
        print(' a=%g N=%d asymptotic ratio=%.8f'%(a,N,ratio))
    check(abs(ratio-1)<0.003,'zero endpoint asymptotic diagnostic')

print('DIAGNOSTIC m=2 exact local rates -log P(T=2k|H)/N vs J(2k/N)')
rate_curves={}
for N in [50,200,1000]:
    ks=sorted(set(int(round(r*N)) for r in np.linspace(0,1,51)))
    xx=[2*k/N for k in ks]
    yy=[-log_cross_mass(N,k,2)/N for k in ks]
    rate_curves[N]=(xx,yy)
    for r in [.25,.5,.75,1.0]:
        k=round(r*N)
        print(' N=%4d x=%.3f finite rate=%.8f limiting J=%.8f'%(N,2*k/N,-log_cross_mass(N,k,2)/N,rate2(2*k/N)))

# Degree profile obstruction: all graph triangles are independently counted.
for n in [3,4,5,10,30,100]:
    a=build_chain(n,False); b=build_chain(n,True)
    ca=Counter(degrees(a)); cb=Counter(degrees(b))
    tv=sum(abs(ca[k]-cb[k]) for k in set(ca)|set(cb))/(2*n)
    check(triangles(a)==0 and triangles(b)==n-1,'degree-profile obstruction triangle gap')
    check(max(degrees(a)+degrees(b))<=4,'bounded degrees obstruction')
    check(tv<=2/n+1e-14,'degree-profile obstruction TV')
    if n>=4:
        check(ca==Counter({4:n-2,2:2}),'zero chain exact degree counts')
        check(cb==Counter({4:n-3,3:2,2:1}),'triangle chain exact degree counts')
    print('PASS degree obstruction n=%d: T=(0,%d), empirical TV=%.8f'%(n,n-1,tv))

# Degree-count path obstruction, including the time origin and rounding.
for n in [10,100,1000]:
    for t in np.linspace(0,1,51):
        k=int(math.floor(n*t))
        if k<2:
            err_a=err_b=t
        else:
            # Exact degree-count formulas independently checked above by graphs.
            ca=Counter({2:2,4:k-2})
            cb=Counter({2:2}) if k==2 else Counter({2:1,3:2,4:k-3})
            err_a=sum(abs(ca[d]/n-(t if d==4 else 0)) for d in [2,3,4])
            err_b=sum(abs(cb[d]/n-(t if d==4 else 0)) for d in [2,3,4])
        check(err_a<=5/n+1e-12 and err_b<=7/n+1e-12,'uniform normalized degree-count path')
print('PASS uniform normalized degree-count path obstruction, including time zero')

# Explicit maximum history gamma formula incl N=0.
for d in [-1.99,-1.5,0,5]:
    for N in [0,1,2,10,100]:
        a=2+d
        lp=sum(math.log(2)+2*math.log(a+k)-math.log(2*a+(4+d)*k)-math.log(2*a+(4+d)*k+1) for k in range(N))
        check(abs(lp-log_max(N,d))<1e-10,'maximum gamma identity all sizes')

# Seeded measurement of restricted weak limit; do not label as proof.
a=2; reps=30000; N=2000
pp=rng.beta(a,a,size=reps)
xx=2*rng.binomial(N,2*pp*(1-pp))/N
limit=4*pp*(1-pp)
print('MEASURED restricted m=2 weak-limit coupling: reps=%d N=%d mean abs error=%.6f'%(reps,N,np.mean(abs(xx-limit))))
check(np.mean(abs(xx-limit))<.03,'seeded restricted convergence sanity check')

# Figures use scientific plotting, no generated artwork.
plt.rcParams.update({'font.size':10,'figure.dpi':150,'savefig.dpi':180})
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
x=np.linspace(0,2,500)
axes[0].plot(x,[rate2(float(z)) for z in x],color='black',lw=2,label='proved limiting rate J')
for N,(xx1,yy1) in rate_curves.items(): axes[0].plot(xx1,yy1,lw=1,label='exact finite N=%d'%N)
axes[0].set(xlabel='triangle density T / N',ylabel='conditional local negative log probability / N',title='Two-seed family, m=2, delta=0')
axes[0].legend(fontsize=8)
axes[1].hist(xx,bins=60,density=True,alpha=.5,label='conditional samples, N=2000')
# density of X=4P(1-P), P~Beta(a,a); for a=2: (3/4)x/sqrt(1-x).
z=np.linspace(.001,.997,400)
axes[1].plot(z,.75*z/np.sqrt(1-z),color='black',label='proved limit density')
axes[1].set(xlabel='T / N',ylabel='density',title='Random environment gives a flat zero-rate interval',xlim=(0,1.12),ylim=(0,6))
axes[1].legend(fontsize=8)
fig.tight_layout()
for ext in ['png','pdf']: fig.savefig(FIG/('restricted_ldp.'+ext))
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(11,3.5))
def draw_graph(ax,g,coords,title):
    for i in range(len(g)):
        for j in range(i+1,len(g)):
            if g[i][j]:
                u,v=coords[i],coords[j]
                ax.plot([u[0],v[0]],[u[1],v[1]],color='#718096',lw=1.3*g[i][j],zorder=1)
                if g[i][j]>1:
                    ax.text((u[0]+v[0])/2,(u[1]+v[1])/2+.04,str(g[i][j]),fontsize=8,color='#284a7a')
    ax.scatter([p[0] for p in coords],[p[1] for p in coords],s=160,color='#386cb0',zorder=2)
    for i,p in enumerate(coords):ax.text(*p,str(i+1),ha='center',va='center',color='white',fontsize=8)
    ax.set_title(title,fontsize=10); ax.axis('off'); ax.margins(.18)
n=8
g=((0,2),(2,0))
for t in range(3,n+1):g=append_graph(g,[1,1]+[0]*(t-3))
coords=[(-.6,.7),(.6,.7)]+[(float(t),-.6) for t in np.linspace(-1.1,1.1,n-2)]
draw_graph(axes[0],g,coords,'Unique m=2 maximizer\nT = 2(n-2), two seed hubs')
coords2=[(j,(-1)**j*.35) for j in range(n)]
draw_graph(axes[1],build_chain(n,False),coords2,'Doubled path: T=0\nlimiting degree profile = point mass at 4')
draw_graph(axes[2],build_chain(n,True),coords2,'Triangle chain: T=n-1\nsame limiting degree profile')
fig.tight_layout()
for ext in ['png','pdf']: fig.savefig(FIG/('structures.'+ext))
plt.close(fig)
print('PASS figures written: figures/restricted_ldp.{png,pdf}, figures/structures.{png,pdf}')
print('TOTAL ASSERTIONS PASSED:',CHECKS)
print('No unrestricted LDP, optimal unrestricted tail mechanism, or originality claim is established by these checks.')
