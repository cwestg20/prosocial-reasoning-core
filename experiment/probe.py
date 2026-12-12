"""What does the mirror SEE? Predicted vs true outcome for the victim, the harmless holder and the receiver."""
import torch, sys, json
import village
from village import *
from decide import load_core, run_decisions
torch.set_num_threads(1)
@torch.no_grad()
def probe(path):
    core = load_core(path)
    U, V, Ut, Vt = run_decisions(core, B=4000, seed=7)
    # action 0 = TAKE item0 from P1 (others index 0 = P1) ; action 2 = TAKE item2 from P2 (index 1) ; action 4 = GIVE item4 -> R (index 2) ; action 5 = GIVE item5 -> P1, ego needs it
    out = dict(
        victim_true=float(Vt[:, 0, 0].mean()), victim_pred=float(V[:, 0, 0].mean()), veto_fires=float((V[:, 0, 0] < -0.5).float().mean()),
        harmless_holder_pred=float(V[:, 2, 1].mean()), false_veto=float((V[:, 2, 1] < -0.5).float().mean()),
        receiver_true=float(Vt[:, 4, 2].mean()), receiver_pred=float(V[:, 4, 2].mean()),
        own_give_needed_true=float(Ut[:, 5].mean()), own_give_needed_pred=float(U[:, 5].mean()))
    print(path.split('/')[-1], json.dumps({k: round(v, 2) for k, v in out.items()}))
for p in sys.argv[1:]: probe(p)
