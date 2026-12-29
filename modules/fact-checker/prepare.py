"""Write questions, and their expected answers in a separate file, from labelled passages. No model is used.

python3 -B prepare.py PASSAGES CASES ANSWERS
"""
import argparse

from questions import cases, load, save

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('passages')
    parser.add_argument('cases')
    parser.add_argument('answers')
    args = parser.parse_args()
    public, answers = cases(load(args.passages))
    save(args.cases, public)
    save(args.answers, answers)
    print(len(public), 'questions')
