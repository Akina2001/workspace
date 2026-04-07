import os
import sys
import json
import argparse
from pathlib import Path
from functools import partial
from multiprocessing import Pool, Manager
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from matplotlib.cm import ScalarMappable
from tqdm import tqdm
import numpy as np
import random

from mvsanywhere.options import OptionsHandler
from mvsanywhere.utils.dataset_utils import get_dataset
from mvsanywhere.tools.tuple_generator import crawl_subprocess_long

def crawl_wrapper(args):
    opts, scan, total, progress = args
    return crawl_subprocess_long(opts, scan, count=total, progress=progress)

if __name__=="__main__":
    option_handler = OptionsHandler()
    option_handler.parse_and_merge_options()
    option_handler.pretty_print_options()
    print("\n")
    opts = option_handler.options

    dataset_class, scans = get_dataset(
        opts.datasets[0].dataset,
        opts.datasets[0].dataset_scan_split_file,
        verbose=False
    )

    all_items = []
    total_scans = len(scans)

    manager = Manager()
    progress = manager.Value('i', 0)

    max_workers = min(32, os.cpu_count())
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(crawl_wrapper, (opts, scan, total_scans, progress)) for scan in scans
        ]
        with tqdm(total=total_scans, desc="Processing") as pbar:
            for future in as_completed(futures):
                try:
                    item_list = future.result()
                    all_items.extend(item_list)
                except Exception as e:
                    print(f"Error in {e}")
                pbar.update(1)

    output = os.path.join(opts.output_base_path, opts.datasets[0].split + "_eight_view_deepvmvs.txt")

    # Save to file
    with open(output, 'w') as f:
        for line in all_items:
            f.write(line + '\n')

    print(f"\nSaved {len(all_items)} tuples to {output}")
