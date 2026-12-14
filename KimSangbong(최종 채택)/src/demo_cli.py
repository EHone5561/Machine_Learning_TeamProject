"""Single executable for the live demo: CSV, folder or ZIP."""
import argparse
from pathlib import Path
from time import perf_counter
from notebook_inference import discover_inputs,run_inference,summarize,export_results
from demo_report import attach_labels,report

def main():
    p=argparse.ArgumentParser(description='ALICE-M1 — classification + quality');p.add_argument('input',type=Path);p.add_argument('--output',type=Path,default=Path('results/runs/demo/predictions.csv'));p.add_argument('--labels',type=Path);p.add_argument('--no-folder-labels',action='store_true');a=p.parse_args()
    t=perf_counter();scan=discover_inputs(a.input);discovery=perf_counter()-t
    if not scan.episodes:p.error('No valid trajectory CSV: '+str(scan.skipped))
    result,failures,elapsed=run_inference(scan)
    if result.empty:p.error('All inferences failed: '+str(failures))
    result,source=attach_labels(result,a.labels,not a.no_folder_labels)
    counts,quality,evaluation,metrics=report(result,source)
    summary=summarize(scan,result,failures,elapsed,discovery);summary.update(metrics)
    print(result[['episode_id','domain','prediction','decision_score','quality_score','true_outcome']].round(3).to_string(index=False))
    print('\nPredicted counts\n',counts.to_string());print('\nQuality by routed domain (0–100)\n',quality.round(2).to_string())
    print(f'\nLabels: {metrics["labelled"]}/{len(result)}; {source}')
    print(evaluation.round(4).to_string(index=False) if len(evaluation) else 'No ground truth: BA/confusion matrix unavailable.')
    if len(evaluation):print('Confusion matrix: rows actual fail/success, columns predicted fail/success; TN FP FN TP.')
    if summary['skipped']:print('Skipped files:',summary['skipped'])
    print('Saved:',export_results(result,scan,a.output,summary))
if __name__=='__main__':main()
