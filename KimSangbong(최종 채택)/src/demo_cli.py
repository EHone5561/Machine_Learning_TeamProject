"""One CPU-only trajectory inference entry point."""
import argparse
from pathlib import Path
from time import perf_counter
from notebook_inference import discover_inputs,run_inference,summarize,export_results

def main():
    p=argparse.ArgumentParser(description="ALICE-M1 Coordination10 (CSV/folder/ZIP)")
    p.add_argument("input",type=Path);p.add_argument("--output",type=Path,default=Path("results/runs/predictions_coordination10.csv"))
    a=p.parse_args();t=perf_counter();scan=discover_inputs(a.input);discovery=perf_counter()-t
    if not scan.episodes: p.error("No valid episode CSVs: "+str(scan.skipped))
    if any(str(s['file']).lower().endswith('.csv') for s in scan.skipped): p.error(str(scan.skipped))
    result,failures,elapsed=run_inference(scan)
    if failures: p.error(str(failures))
    summary=summarize(scan,result,failures,elapsed,discovery)
    print(summary); print(result[['episode_id','domain','prediction','decision_score','cluster_id','quality_score']].to_string(index=False))
    export_results(result,scan,a.output,summary)
if __name__=="__main__":main()
