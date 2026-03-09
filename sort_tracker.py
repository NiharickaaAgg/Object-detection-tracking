import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou(bb_test, bb_gt):
    xx1 = max(bb_test[0], bb_gt[0])
    yy1 = max(bb_test[1], bb_gt[1])
    xx2 = min(bb_test[2], bb_gt[2])
    yy2 = min(bb_test[3], bb_gt[3])
    w = max(0., xx2 - xx1)
    h = max(0., yy2 - yy1)
    intersection = w * h
    area_test = (bb_test[2]-bb_test[0]) * (bb_test[3]-bb_test[1])
    area_gt   = (bb_gt[2]-bb_gt[0])   * (bb_gt[3]-bb_gt[1])
    union = area_test + area_gt - intersection
    return intersection / union if union > 0 else 0


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ], dtype=float)
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ], dtype=float)
        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hit_streak = 0
        self.age = 0

    def _convert_bbox_to_z(self, bbox):
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.
        y = bbox[1] + h / 2.
        s = w * h
        r = w / float(h) if h != 0 else 1
        return np.array([[x], [y], [s], [r]])

    def _convert_x_to_bbox(self, x):
        s, r = x[2], x[3]
        w = np.sqrt(abs(s * r))
        h = abs(s) / w if w != 0 else 0
        return np.array([
            x[0] - w/2., x[1] - h/2.,
            x[0] + w/2., x[1] + h/2.
        ]).flatten()

    def update(self, bbox):
        self.time_since_update = 0
        self.hit_streak += 1
        self.kf.update(self._convert_bbox_to_z(bbox))

    def predict(self):
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self._convert_x_to_bbox(self.kf.x)

    def get_state(self):
        return self._convert_x_to_bbox(self.kf.x)


class Sort:
    def __init__(self, max_age=5, min_hits=2, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        self.frame_count += 1
        predicted = []
        to_del = []
        for i, trk in enumerate(self.trackers):
            p = trk.predict()
            if np.any(np.isnan(p)):
                to_del.append(i)
            else:
                predicted.append(p)
        for i in reversed(to_del):
            self.trackers.pop(i)

        matched_indices = {}
        if len(predicted) > 0 and len(detections) > 0:
            iou_matrix = np.zeros((len(detections), len(predicted)))
            for d, det in enumerate(detections):
                for t, pred in enumerate(predicted):
                    iou_matrix[d, t] = iou(det[:4], pred)
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            for r, c in zip(row_ind, col_ind):
                if iou_matrix[r, c] >= self.iou_threshold:
                    matched_indices[r] = c

        for d, det in enumerate(detections):
            if d in matched_indices:
                self.trackers[matched_indices[d]].update(det[:4])
            else:
                self.trackers.append(KalmanBoxTracker(det[:4]))

        results = []
        for trk in self.trackers:
            if (trk.time_since_update < self.max_age and
                    (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                bbox = trk.get_state()
                results.append([*bbox, trk.id + 1])

        self.trackers = [t for t in self.trackers if t.time_since_update < self.max_age]
        return np.array(results) if results else np.empty((0, 5))