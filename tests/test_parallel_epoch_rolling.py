"""Bounded concurrency/snapshot tests; no full rolling NN fit is launched."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import src.parallel_epoch_rolling as parallel
from src.convergence_refit import TrainingSession
from src.insample_architecture import (InSampleArchitectureConfig,
    architecture_spec, make_warm_started_joint_model, state_checksum)
from src.score_nn import NegativeLogDensityDerivativeNN


def _config(joint_epochs=30):
    return replace(InSampleArchitectureConfig(), final_two_step_epochs=200,
                   final_one_step_epochs=joint_epochs, boundary_threshold=.01)


class _FakeTrainingSession:
    def __init__(self, architecture, returns, *, config, device):
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.zero_()
        self.epoch = 0
        self.returns = returns
        self.optimizer = SimpleNamespace(state_dict=lambda: {'step': self.epoch,
            'moment': torch.tensor(float(self.epoch))})

    def update(self):
        self.epoch += 1
        with torch.no_grad():
            self.model.weight.add_(1)


class ParallelEpochRollingTests(unittest.TestCase):
    def test_six_labels_distinguish_source_epoch_and_joint_horizon(self):
        labels = parallel.model_labels()
        self.assertEqual(len(set(labels)), 6)
        self.assertEqual(labels[-2:], ('GAS-NN-one-step-init30-e30', 'GAS-NN-one-step-init200-e30'))
        self.assertEqual(parallel.model_labels(20)[-1], 'GAS-NN-one-step-init200-e20')
        with self.assertRaises(ValueError):
            parallel.model_labels(21)

    def test_snapshot30_is_immutable_as_same_optimizer_reaches200(self):
        with patch.object(parallel, 'TrainingSession', _FakeTrainingSession):
            trajectory, snapshots, _ = parallel._score_trajectory(np.array([-1.,1.]), _config(), torch.device('cpu'), 'A3')
        self.assertEqual(trajectory.epoch, 200)
        self.assertEqual(float(trajectory.model.weight.detach()), 200.)
        self.assertEqual(float(snapshots[30]['state']['weight']), 30.)
        self.assertEqual(float(snapshots[30]['optimizer']['moment']), 30.)
        snapshot_session = parallel._snapshot_session(trajectory, snapshots[30])
        self.assertIsNone(snapshot_session.optimizer)
        self.assertEqual(state_checksum(snapshot_session.model), snapshots[30]['checksum'])
        with torch.no_grad():
            trajectory.model.weight.add_(100)
        self.assertEqual(float(snapshot_session.model.weight.detach()), 30.)
        self.assertEqual(float(snapshots[200]['state']['weight']), 200.)

    def test_parametric_jobs_dispatched_before_neural_and_joined_after_it(self):
        events = []
        config = _config()
        labels = parallel.model_labels()
        class FakeFuture:
            def __init__(self, label, pid):
                self.label, self.pid = label, pid
            def result(self):
                events.append('result:'+self.label)
                now = time.perf_counter()
                return dict(record={'model':self.label}, checkpoint={},
                    worker=dict(model=self.label,pid=self.pid,started_perf_counter=now-.01,
                        ended_perf_counter=now,elapsed_seconds=.01,cuda_initialized=False))
            def cancel(self):
                events.append('cancel')
        class FakeExecutor:
            def submit(self, fn, label, distribution, values, received_config):
                events.append('submit:'+label)
                self_test.assertIs(fn, parallel._fit_parametric_worker)
                self_test.assertEqual(received_config, config)
                np.testing.assert_allclose(values, [-1.,0.,1.])
                return FakeFuture(label, 101 if label=='GAS-Normal' else 102)
        self_test = self
        def neural(values, **kwargs):
            events.append('neural')
            self.assertEqual(kwargs['joint_epochs'],30)
            return ({label:dict(model=label) for label in labels[2:]}, {}, {}, {})
        with patch.object(parallel, '_fit_neural_snapshots', side_effect=neural):
            result = parallel.fit_parallel_epoch_window([1.,2.,3.],config=config,
                device=torch.device('cpu'),executor=FakeExecutor())
        self.assertEqual(events,['submit:GAS-Normal','submit:GAS-Student-t','neural',
                                 'result:GAS-Normal','result:GAS-Student-t'])
        self.assertEqual(tuple(row['model'] for row in result.models),labels)
        self.assertEqual(result.normalization['mean'],2.)
        self.assertTrue(result.audit['parallel']['two_distinct_cpu_workers'])
        self.assertFalse(result.audit['future_returns_supplied_to_fit'])

    def test_worker_jobs_are_cancelled_when_neural_branch_fails(self):
        futures=[]
        class FakeFuture:
            cancelled=False
            def cancel(self):self.cancelled=True
        class FakeExecutor:
            def submit(self,*args):
                future=FakeFuture();futures.append(future);return future
        with patch.object(parallel,'_fit_neural_snapshots',side_effect=FloatingPointError('density failure')):
            with self.assertRaisesRegex(FloatingPointError,'density failure'):
                parallel.fit_parallel_epoch_window([-1.,1.],config=_config(),
                    device=torch.device('cpu'),executor=FakeExecutor())
        self.assertEqual(len(futures),2)
        self.assertTrue(all(f.cancelled for f in futures))

    def test_each_snapshot_gets_its_own_exact_warm_start_and_fresh_adam(self):
        # Constructor/optimizer checks only: no optimization or likelihood run.
        config=_config(); parameters=dict(omega=-.004,alpha=.27,beta=.98)
        score=NegativeLogDensityDerivativeNN(architecture_spec('A3').network_config)
        first,audit1=make_warm_started_joint_model('A3',score,parameters,config=config,device=torch.device('cpu'))
        with torch.no_grad():
            next(score.parameters()).add_(.1)
        second,audit2=make_warm_started_joint_model('A3',score,parameters,config=config,device=torch.device('cpu'))
        sessions=[TrainingSession('A3',np.array([-1.,.4,.6]),config=config,device=torch.device('cpu'),joint_model=m)
                  for m in (first,second)]
        self.assertTrue(audit1.values_match and audit2.values_match)
        self.assertNotEqual(audit1.source_state_checksum,audit2.source_state_checksum)
        self.assertTrue(all(not session.optimizer.state for session in sessions))
        self.assertIsNot(sessions[0].optimizer,sessions[1].optimizer)
        self.assertFalse({id(p) for p in first.parameters()} & {id(p) for p in second.parameters()})

    def test_two_real_cpu_processes_pickle_fits_and_match_serial_normal(self):
        config=_config()
        rng=np.random.default_rng(849)
        raw=rng.standard_t(5,size=48)
        values=raw-raw.mean()
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),
            initializer=parallel.initialize_parametric_worker,initargs=(1,)) as executor:
            futures=[executor.submit(parallel._fit_parametric_worker,label,distribution,values,config)
                for label,distribution in [('GAS-Normal','normal'),('GAS-Student-t','student_t')]]
            results=[future.result(timeout=120) for future in futures]
        self.assertEqual(len({r['worker']['pid'] for r in results}),2)
        self.assertTrue(all(r['worker']['pid']!=os.getpid() for r in results))
        self.assertTrue(all(not r['worker']['cuda_initialized'] for r in results))
        self.assertTrue(all(r['worker']['torch_cpu_threads']==1 for r in results))
        self.assertTrue(all(all(p['num_threads']==1 for p in r['worker']['threadpools']) for r in results))
        from threadpoolctl import threadpool_limits
        from src.gas import GasModel
        from src.fixed_epoch_rolling import _next_state
        # Compare to a CPU fit without invoking the worker-only CUDA guard in the parent.
        with threadpool_limits(limits=1):
            serial=GasModel('normal', variance_floor=config.variance_floor,
                            variance_ceiling=config.variance_ceiling).fit(values, number_of_starts=3)
        self.assertAlmostEqual(results[0]['record']['forecast_f'],_next_state(serial,config),places=12)
        self.assertEqual(results[0]['record']['parameters'],serial.parameters)


if __name__=='__main__':unittest.main()
