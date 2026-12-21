import csv, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EXP, 'phase3', 'code'))
import run_phase3
run_phase3.CKPTS[('Cogentco', 'gnn')][12] = 'cogentco_gnn_s12/ckpt_ep500.pt'
run_phase3.CKPT_ROOT = os.path.join(EXP, 'phase4', 'checkpoints')
OUT = os.path.join(EXP, 'phase4', 'results')
STREAMS = list(range(101, 116))

def run(scale):
    path = os.path.join(OUT, f'load_cogentco_gnn_s12_{scale}.csv')
    if os.path.exists(path):
        with open(path) as f:
            if sum(1 for _ in f) == 16:
                return scale, 'cached'
    t0 = time.time()
    rows, _ = run_phase3.eval_rl('Cogentco', 'gnn', 12, STREAMS, scale=scale)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)
    return scale, round(time.time() - t0)

if __name__ == '__main__':
    with Pool(3) as p:
        print(p.map(run, [0.5, 1.5, 2.0]), flush=True)
