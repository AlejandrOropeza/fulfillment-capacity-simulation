from pathlib import Path
import csv
import heapq
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

SEED = 20261206
REPLICATIONS = 30
DAYS = 22
SHIFT = 480
MONTHLY_ORDERS = 13000
BASE = 7
MAX_STAFF = 20
SERVICE = (3, 5, 7)
TARGET_UTILIZATION = 0.85
WAIT_LIMIT = 30
SERVICE_TARGET = 0.95
HOURLY_COST = 100
FLEX_HOURLY_COST = 130
MARGIN = 2
OUTPUT = Path(__file__).resolve().parent / 'results'


def inputs(seed):
    rng = np.random.default_rng(seed)
    factors = rng.lognormal(-0.5 * 0.30**2, 0.30, DAYS)
    forecast = MONTHLY_ORDERS / DAYS * factors
    days = []
    for demand in forecast:
        count = rng.poisson(demand)
        arrivals = np.sort(rng.uniform(0, SHIFT, count))
        durations = rng.triangular(*SERVICE, count)
        days.append((demand, arrivals, durations))
    return days


def simulate(days, flexible):
    waits, cycles = [], []
    cost = hours = busy = overtime = 0.0
    staff = []
    for forecast, arrivals, durations in days:
        capacity = BASE
        if flexible:
            capacity = min(MAX_STAFF, max(BASE, int(np.ceil(forecast * np.mean(SERVICE) / (SHIFT * TARGET_UTILIZATION)))))
        staff.append(capacity)
        servers = [(0.0, i) for i in range(capacity)]
        heapq.heapify(servers)
        for arrival, duration in zip(arrivals, durations):
            available, worker = heapq.heappop(servers)
            start = max(arrival, available)
            finish = start + duration
            waits.append(start - arrival)
            cycles.append(finish - arrival)
            busy += duration / 60
            heapq.heappush(servers, (finish, worker))
        extra = sum(max(0, finish - SHIFT) / 60 for finish, _ in servers)
        overtime += extra
        hours += capacity * SHIFT / 60 + extra
        cost += (BASE * HOURLY_COST + (capacity - BASE) * FLEX_HOURLY_COST) * SHIFT / 60
        cost += sum(max(0, finish - SHIFT) / 60 * 1.5 * (HOURLY_COST if worker < BASE else FLEX_HOURLY_COST) for finish, worker in servers)
    return dict(orders=len(waits), wait=np.mean(waits), cycle=np.mean(cycles), service=np.mean(np.array(waits) <= WAIT_LIMIT), utilization=busy / hours, cost=cost, unit_cost=cost / len(waits), staff=np.mean(staff), overtime=overtime)


def interval(values):
    x = np.asarray(values)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    h = stats.t.ppf(.975, n-1) * se
    return dict(mean=mean, variance=sd**2, sd=sd, se=se, minimum=x.min(), maximum=x.max(), half_width=h, lower=mean-h, upper=mean+h)


def write_csv(name, rows):
    with (OUTPUT / name).open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    seeds = np.random.SeedSequence(SEED).spawn(3 * REPLICATIONS)
    rows = []
    for i in range(REPLICATIONS):
        for experiment, scenario, seed in [('independent', 'A', seeds[i]), ('independent', 'B', seeds[i+REPLICATIONS]), ('CRN', 'A', seeds[i+2*REPLICATIONS]), ('CRN', 'B', seeds[i+2*REPLICATIONS])]:
            rows.append(dict(experiment=experiment, scenario=scenario, replication=i+1, **simulate(inputs(seed), scenario=='B')))
    write_csv('replications.csv', rows)
    groups = {(e,s): [r for r in rows if r['experiment']==e and r['scenario']==s] for e in ('independent','CRN') for s in ('A','B')}
    summary = []
    for (e,s), group in groups.items():
        for metric in ('orders','wait','cycle','service','utilization','cost','unit_cost','staff','overtime'):
            summary.append(dict(experiment=e, scenario=s, metric=metric, **interval([r[metric] for r in group])))
    write_csv('summary.csv', summary)
    a,b,pa,pb = [np.array([r['wait'] for r in groups[k]]) for k in [('independent','A'),('independent','B'),('CRN','A'),('CRN','B')]]
    va,vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    delta = a.mean()-b.mean()
    h = stats.t.ppf(.975,df)*np.sqrt(va+vb)
    paired = interval(pa-pb)
    n = 2
    while stats.t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)>MARGIN:
        n += 1
    tests = [dict(metric=k,value=v) for k,v in dict(welch_difference=delta,welch_df=df,welch_lower=delta-h,welch_upper=delta+h,paired_difference=paired['mean'],paired_lower=paired['lower'],paired_upper=paired['upper'],crn_covariance=np.cov(pa,pb,ddof=1)[0,1],crn_variance_reduction=1-(pa-pb).var(ddof=1)/(pa.var(ddof=1)+pb.var(ddof=1)),required_replications=n,additional_replications=max(0,n-REPLICATIONS),shapiro_A=stats.shapiro(a).statistic,shapiro_p_A=stats.shapiro(a).pvalue,shapiro_B=stats.shapiro(b).statistic,shapiro_p_B=stats.shapiro(b).pvalue,shapiro_p_CRN_difference=stats.shapiro(pa-pb).pvalue).items()]
    for s in ('A','B'):
        group=groups['independent',s]
        tests.append(dict(metric='probability_month_service_failure_'+s,value=np.mean([r['service']<SERVICE_TARGET for r in group])))
        tests.append(dict(metric='mean_order_wait_exceedance_'+s,value=1-np.mean([r['service'] for r in group])))
    write_csv('tests.csv',tests)
    for s,x in [('A',a),('B',b)]:
        fig,ax=plt.subplots()
        stats.probplot(x,dist='norm',plot=ax)
        ax.set_title('Q-Q: escenario '+s)
        fig.tight_layout()
        fig.savefig(OUTPUT / ('qq_'+s+'.png'),dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots()
    ax.boxplot([a,b],tick_labels=['Fija','Flexible'])
    ax.set_ylabel('Espera media mensual (min)')
    fig.tight_layout()
    fig.savefig(OUTPUT/'comparison.png',dpi=180)
    plt.close(fig)
    print('Results:',OUTPUT)


if __name__ == '__main__':
    main()
