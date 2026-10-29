"""Single-run process controller used by the authenticated training panel."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading

from .training_data import public_audit, scan_dataset


class TrainingManager:
    def __init__(self,cache,project):
        self.cache=Path(cache).resolve();self.project=Path(project).resolve();self.reports=self.project/'reports'/'training';self.checkpoints=self.project/'outputs'/'training'
        self.reports.mkdir(parents=True,exist_ok=True);self.checkpoints.mkdir(parents=True,exist_ok=True);self.process=None;self.log=None;self.lock=threading.Lock()

    def audit(self):return public_audit(scan_dataset(self.cache))

    def start(self,settings):
        with self.lock:
            if self.process and self.process.poll() is None:raise ValueError('A training run is already active')
            epochs=int(settings.get('epochs',3));batch=int(settings.get('batch_size',1));maximum=int(settings.get('max_frames',256));lr=float(settings.get('learning_rate',3e-4))
            if not 1<=epochs<=500 or not 1<=batch<=16 or not 0<=maximum<=100000 or not 1e-6<=lr<=.1:raise ValueError('Invalid training settings')
            run_id=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
            report=self.reports/run_id;checkpoint=self.checkpoints/run_id;log_path=self.reports/f'{run_id}.log';self.log=log_path.open('ab')
            command=[sys.executable,'-m','auto_labeling.pointpillars_train','--cache',str(self.cache),'--report',str(report),'--checkpoint',str(checkpoint),'--epochs',str(epochs),'--batch-size',str(batch),'--learning-rate',str(lr),'--max-frames',str(maximum)]
            self.process=subprocess.Popen(command,cwd=self.project,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True);return dict(run_id=run_id,pid=self.process.pid)

    def stop(self):
        with self.lock:
            if not self.process or self.process.poll() is not None:return False
            self.process.terminate();return True

    def runs(self):
        result=[]
        for directory in sorted(self.reports.glob('20*'),reverse=True):
            if not directory.is_dir():continue
            status={};metrics={}
            try:status=json.loads((directory/'status.json').read_text())
            except Exception:status={'state':'starting','run_id':directory.name}
            try:metrics=json.loads((directory/'latest_metrics.json').read_text())
            except Exception:pass
            result.append(dict(**status,metrics=metrics,report=str(directory)))
        return result

    def status(self):
        active=bool(self.process and self.process.poll() is None);return dict(active=active,pid=self.process.pid if active else None,runs=self.runs())

