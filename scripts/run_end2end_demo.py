import os
import sys
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.train_gen import main as train_gen_main
from scripts.train import main as train_main
from scripts.plot_paper_figs import main as plot_main
from scripts.evaluate_batch import main as eval_main
from scripts.infer import main as infer_main

def set_argv(args):
    sys.argv = ["prog"] + args

def main():
    set_argv(["6", "4", "5"])
    train_gen_main()
    train_main()
    plot_main()
    eval_main()
    set_argv(["gen:6x4"])
    infer_main()
    set_argv([os.path.join(ROOT, "data", "raw", "tiny.txt")])
    infer_main()

if __name__ == "__main__":
    main()
