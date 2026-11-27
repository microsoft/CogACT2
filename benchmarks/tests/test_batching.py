"""Exercise FIFO routing, partial batches and failure/shutdown without a model."""
import threading
import unittest

from benchmarks.inference.batching import BatchQueue, batching_metadata


class BatchingTest(unittest.TestCase):
    def test_default_batch_size_and_wait(self):
        queue = BatchQueue(lambda inputs: inputs["seed"])
        self.addCleanup(queue.close)
        self.assertEqual(batching_metadata()["batch_size"], 1)
        self.assertEqual((queue.maximum, queue.wait_seconds), (1, 0))

    def test_reject_invalid_settings(self):
        for size, wait in ((0, 20), (True, 20), (1.5, 20), (4, -1), (4, float('nan')), (4, float('inf'))):
            with self.subTest(size=size, wait=wait), self.assertRaises(ValueError):
                batching_metadata(size, wait)
        self.assertEqual(batching_metadata(1, 20)["batching"]["batch_wait_ms"], 0)

    def test_fifo_partial_batches_and_no_padding(self):
        entered, release = threading.Event(), threading.Event()
        calls, threads = [], set()

        def predict(inputs):
            calls.append(inputs['seed'])
            threads.add(threading.get_ident())
            if len(calls) == 1:
                entered.set()
                self.assertTrue(release.wait(5))
            return inputs['seed']

        q = BatchQueue(predict, 4, 0)
        self.addCleanup(q.close)
        self.addCleanup(release.set)
        futures = [q.submit({'seed': [0]})]
        self.assertTrue(entered.wait(5))
        futures += [q.submit({'seed': [i]}) for i in range(1, 11)]
        release.set()
        self.assertEqual([f.result(5) for f in futures], list(range(11)))
        self.assertEqual(calls, [[0], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10]])
        self.assertEqual(len(threads), 1)

    def test_partial_batch_flushes_and_close_rejects_new_requests(self):
        q = BatchQueue(lambda x: x['seed'], 4, 20)
        self.addCleanup(q.close)
        self.assertEqual(q.submit({'seed': [7]}).result(5), 7)
        remaining = q.submit({'seed': [8]})
        q.close()
        self.assertEqual(remaining.result(1), 8)
        self.assertFalse(q.thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            q.submit({'seed': [9]}).result(1)

    def test_different_optional_fields_keep_fifo_without_poisoning_queue(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        def predict(inputs):
            calls.append(inputs['seed'])
            if inputs['seed'] == [0]:
                entered.set()
                self.assertTrue(release.wait(5))
            return inputs['seed']

        q = BatchQueue(predict, 4, 0)
        self.addCleanup(q.close)
        self.addCleanup(release.set)
        futures = [q.submit({'seed': [0]})]
        self.assertTrue(entered.wait(5))
        for i in range(1, 6):
            item = {'seed': [i]}
            if i in (3, 4):
                item['camera'] = [None]
            futures.append(q.submit(item))
        release.set()
        self.assertEqual([f.result(5) for f in futures], list(range(6)))
        self.assertEqual(calls, [[0], [1, 2], [3, 4], [5]])
        with self.assertRaises(ValueError):
            q.submit({'seed': [1, 2]})

    def test_model_failure_or_wrong_count_fails_pending_and_future_requests(self):
        for wrong_count in (False, True):
            entered, release = threading.Event(), threading.Event()

            def predict(inputs):
                entered.set()
                self.assertTrue(release.wait(5))
                if wrong_count:
                    return []
                raise RuntimeError('model failure')

            q = BatchQueue(predict, 4, 0)
            self.addCleanup(q.close)
            self.addCleanup(release.set)
            first = q.submit({'seed': [0]})
            self.assertTrue(entered.wait(5))
            pending = q.submit({'seed': [1]})
            release.set()
            for future in (first, pending):
                with self.assertRaises(RuntimeError):
                    future.result(5)
            with self.assertRaises(RuntimeError):
                q.submit({'seed': [2]}).result(1)
            q.close()


if __name__ == '__main__':
    unittest.main()
