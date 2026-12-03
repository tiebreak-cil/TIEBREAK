import json
import time
import argparse
import torch
from trainer import train

def _warmup_cuda(max_tries=10, delay=3):
    if not torch.cuda.is_available():
        return
    for attempt in range(1, max_tries + 1):
        try:
            torch.zeros(1, device="cuda")
            return
        except RuntimeError as e:
            print(f"[cuda warmup] attempt {attempt}/{max_tries} failed: {e}")
            if attempt == max_tries:
                raise
            time.sleep(delay)

def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args) # Converting argparse Namespace to a dict.
    args.update(param) # Add parameters from json

    _warmup_cuda()
    train(args)

def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple pre-trained incremental learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/simplecil.json',
                        help='Json file of settings.')
    return parser

if __name__ == '__main__':
    main()
