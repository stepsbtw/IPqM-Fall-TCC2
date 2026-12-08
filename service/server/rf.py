"""Read IPQ2 Flat Random Forests, with the same inference as Recognition.java."""
import struct
import numpy as np


class RandomForest:
    def __init__(self, path):
        with open(path, 'rb') as f:
            def read(n):
                data = f.read(n)
                if len(data) != n:
                    raise ValueError('Truncated IPQ2 model')
                return data

            def ints(n=1):
                return struct.unpack('>' + 'i'*n, read(4*n))

            def doubles(n):
                return np.frombuffer(read(8*n), dtype='>f8').astype(np.float64)

            if read(4) != b'IPQ2':
                raise ValueError('Invalid IPQ2 model')
            self.n_features_in_, c = ints(2)
            n = self.n_features_in_
            if n not in range(28, 169, 28) or c != 28:
                raise ValueError('Invalid feature or class count')
            self.classes_ = np.array([read(struct.unpack('>H', read(2))[0]).decode('ascii') for _ in range(c)])
            self.mean, self.scale = doubles(n), doubles(n)
            if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
                raise ValueError('Invalid scaler')
            count, = ints()
            if not 1 <= count <= 10000:
                raise ValueError('Invalid tree count')
            self.trees = []
            node_struct = struct.Struct('>iid')
            leaf_struct = struct.Struct('>Bd')
            for _ in range(count):
                size, leaves, nonzero = ints(3)
                if not 0 < leaves <= size or not leaves <= nonzero <= leaves*c:
                    raise ValueError('Invalid tree size')
                feature = np.empty(size, np.int32)
                left = np.zeros(size, np.int32)
                right = np.zeros(size, np.int32)
                threshold = np.zeros(size, np.float64)
                starts = np.empty(leaves+1, np.int32)
                classes = np.empty(nonzero, np.uint8)
                probabilities = np.empty(nonzero, np.float64)
                leaf = pos = 0
                for i in range(size):
                    k, = ints()
                    if k == -1:
                        length, = ints()
                        if leaf >= leaves or not 1 <= length <= c or pos+length > nonzero:
                            raise ValueError('Invalid leaf')
                        feature[i] = -1-leaf
                        starts[leaf] = pos
                        leaf += 1
                        for j, p in leaf_struct.iter_unpack(read(length*9)):
                            if j >= c or not np.isfinite(p) or not 0 <= p <= 1:
                                raise ValueError('Invalid probability')
                            classes[pos], probabilities[pos] = j, p
                            pos += 1
                    else:
                        l, r, t = node_struct.unpack(read(16))
                        if not 0 <= k < n or not i < l < size or not i < r < size or not np.isfinite(t):
                            raise ValueError('Invalid decision node')
                        feature[i], left[i], right[i], threshold[i] = k, l, r, t
                if leaf != leaves or pos != nonzero:
                    raise ValueError('Invalid leaf count')
                starts[leaves] = pos
                self.trees.append((feature, left, right, threshold, starts, classes, probabilities))
            if f.read(1):
                raise ValueError('Unexpected trailing model data')

    def predict_proba(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError('Invalid features')
        # StandardScaler applies two in-place float32 operations in sklearn.
        x = (x - self.mean).astype(np.float32)
        x = (x / self.scale).astype(np.float32)
        out = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for row, p in zip(x, out):
            for feature, left, right, threshold, starts, classes, values in self.trees:
                node = 0
                while feature[node] >= 0:
                    node = left[node] if row[feature[node]] <= threshold[node] else right[node]
                leaf = -1-int(feature[node])
                a, b = starts[leaf:leaf+2]
                p[classes[a:b]] += values[a:b]
        return out / len(self.trees)

    def predict(self, features):
        return self.classes_[self.predict_proba(features).argmax(axis=1)]
