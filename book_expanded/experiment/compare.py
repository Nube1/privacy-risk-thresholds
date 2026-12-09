"""Reproduce tables in the expanded edition. Run with Python, NumPy and SciPy."""
from pathlib import Path
import csv
import json
import math
import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / 'design.json').read_text())
rng = np.random.default_rng(cfg['seed'])
reps, n = cfg['replicates'], cfg['audit_draws']
tau, alpha = cfg['risk_tolerance'], cfg['alpha']
names = ('Point', 'Bound', 'Protocol', 'Oracle')

def pooled(base, gain, k):
    if k == 1:
        return base
    return 1 - (1 - base) * (1 - gain) ** (k - 1)

def cutoff(size, level):
    # Invert the exact one-sided binomial test, including its endpoint.
    counts = np.arange(size + 1)
    return int(max(counts[binom.cdf(counts, size, tau) <= level], default=-1))

def sample(size, risk):
    # Independent draws, with replacement, from two equally common risk strata.
    delta = cfg['stratum_offset']
    low = rng.binomial(size, 0.5, reps)
    return rng.binomial(low, risk-delta) + rng.binomial(size-low, risk+delta)

def upper_lookup(size):
    from scipy.stats import beta
    x = np.arange(size)
    return np.r_[beta.ppf(1-alpha, x+1, size-x), 1.]

def write_csv(name, rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def limits(values):
    return float(values.mean()), float(values.std(ddof=1)/math.sqrt(len(values)))

rows, trajectories, differences = [], [], []
half = n//2
upper = upper_lookup(n)
for register, base in cfg['registers'].items():
    any_false = {name:np.zeros(reps,dtype=bool) for name in names}
    for k in cfg['horizons']:
        challenge = pooled(base,cfg['challenge_gain'],k)
        truth = pooled(base,cfg['evaluation_gain'],k)
        first, second, stress = sample(half,base),sample(half,base),sample(half,challenge)
        declared = first+second
        safe = truth <= tau
        approve = [declared <= n*tau, declared <= cutoff(n,alpha),
                   (first <= cutoff(half,alpha)) & (stress <= cutoff(half,alpha)),
                   np.full(reps,safe)]
        exact = [binom.cdf(int(n*tau),n,base), binom.cdf(cutoff(n,alpha),n,base),
                 binom.cdf(cutoff(half,alpha),half,base)*binom.cdf(cutoff(half,alpha),half,challenge),
                 float(safe)]
        for idx,(name,a,prob) in enumerate(zip(names,approve,exact)):
            rate,se=limits(a)
            assert abs(rate-prob) <= 6*math.sqrt(prob*(1-prob)/reps)+1/reps
            rows.append(dict(register=register,horizon=k,policy=name,declared=base,challenge=challenge,
                evaluation=truth,safe=safe,approvals=int(a.sum()),trials=reps,approval_rate=rate,
                approval_mcse=se,exact_approval=prob,false_approval=rate if not safe else '',
                unnecessary_withholding=1-rate if safe else '',expected_harms_per_request=rate*truth,
                forgone_safe_releases_per_request=(1-rate)*int(safe),
                coverage_declared=float((upper[declared]>=base-1e-12).mean()) if name=='Bound' else ''))
        for idx in (0,1):
            diff,se=limits(approve[2].astype(float)-approve[idx].astype(float))
            differences.append(dict(register=register,horizon=k,contrast='Protocol minus '+names[idx],difference=diff,
                                    paired_mcse=se,ci_low=diff-1.96*se,ci_high=diff+1.96*se))
        local=alpha/len(cfg['horizons'])
        budgeted=[approve[0],declared<=cutoff(n,local),
                  (first<=cutoff(half,local)) & (stress<=cutoff(half,local)),approve[3]]
        for name,a in zip(names,budgeted):
            any_false[name] |= a & (not safe)
    for name,a in any_false.items():
        rate,se=limits(a)
        trajectories.append(dict(register=register,policy=name,
                                 any_unsafe_approval=rate,mcse=se))
write_csv('results.csv',rows)
write_csv('paired.csv',differences)
write_csv('programme.csv',trajectories)
def tab(name,lines):
    labels = (['Register','Vintages','Evaluation',*names] if name=='approvals.tex' else ['Register',*names])
    layout = 'l'+'r'*(len(labels)-1)
    body = [' & '.join(line)+r' \\' for line in lines]
    contents = [r'\begin{tabular}{'+layout+r'}\toprule',' & '.join(labels)+r' \\\midrule',*body,r'\bottomrule\end{tabular}']
    (HERE/name).write_text('\n'.join(contents)+'\n')
tab('approvals.tex',[[r[0]['register'],str(r[0]['horizon']),f"{r[0]['evaluation']:.3f}"]
                    +[f"{100*x['approval_rate']:.1f}" for x in r]
                    for r in (rows[i:i+4] for i in range(0,len(rows),4))])
tab('programme.tex',[[r[0]['register']]+[f"{100*x['any_unsafe_approval']:.1f}" for x in r]
                     for r in (trajectories[i:i+4] for i in range(0,len(trajectories),4))])
print((HERE/'approvals.tex').read_text(), (HERE/'programme.tex').read_text())
print('critical counts',cutoff(n,alpha),cutoff(half,alpha))

# Sensitivity of the exact decision probability to the challenge used for auditing.
base = cfg['registers']['Low']
k = max(cfg['horizons'])
exact_curve = []
for gain in np.linspace(0, 0.020, 101):
    risk = pooled(base, gain, k)
    exact_curve.append(dict(gain=gain, challenge_risk=risk,
        approval=binom.cdf(cutoff(half,alpha),half,base)*binom.cdf(cutoff(half,alpha),half,risk)))
write_csv('sensitivity.csv',exact_curve)
summary = []
for name in names:
    cells = [row for row in rows if row['policy']==name]
    safe = [row for row in cells if row['safe']]
    unsafe_approvals = sum(row['approvals'] for row in cells if not row['safe'])
    approvals = sum(row['approvals'] for row in cells)
    summary.append(dict(policy=name,unsafe_approvals=unsafe_approvals,all_approvals=approvals,
        unsafe_fraction_among_approved=unsafe_approvals/approvals,
        lost_safe_fraction=1-sum(row['approvals'] for row in safe)/(reps*len(safe)),
        expected_disclosures_per_request=np.mean([row['expected_harms_per_request'] for row in cells])))
write_csv('case_mix.csv',summary)
