import json
import socket
import unittest

from controller import api
from test_sealed_forest import SealedForestTest


class ApiPrivacyTest(SealedForestTest):
    def test_aggregate_feedback_does_not_expose_private_payloads(self):
        accepted = self.forest.enqueue('validate', self.branch, 1, 1, 0)
        private = dict(state='valid', score=.5, n=1, latency_mean=.2,
                       reason='PRIVATE_QUESTION', predictions=['PRIVATE_ANSWER'])
        self.forest.db.execute('UPDATE jobs SET state=?,result=? WHERE id=?',
                               ('valid', json.dumps(private), accepted['job']))
        server = api(self.forest.root)
        try:
            for operation in ('status', 'feedback', 'experience'):
                with socket.socket(socket.AF_UNIX) as connection:
                    connection.connect(self.config['control_socket'])
                    request = {'operation': operation, 'job': accepted['job']}
                    connection.sendall(json.dumps(request).encode() + b'\n')
                    payload = connection.makefile('rb').readline()
                self.assertTrue(json.loads(payload)['ok'])
                self.assertNotIn(b'PRIVATE_', payload)
                self.assertNotIn(b'questions.jsonl', payload)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
