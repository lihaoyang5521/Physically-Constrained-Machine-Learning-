# custom_pickle.py
import pickle
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA


class AdvancedKNNImputer(KNNImputer):
    """
    加强版 KNN 插补：
    - 只用指定列(distance_features)计算距离，支持维度加权(feature_weights)
    - 距离空间先做稳健标准化(median/MAD)
    - 可选 PCA 到保留95%方差（或指定 n_components），仅用于邻居计算；回填仍对原列生效
    """
    def __init__(self,
                 n_neighbors=9,
                 weights='distance',
                 metric='nan_euclidean',
                 distance_features=None,
                 feature_weights=None,
                 robust_scale_in_distance=True,
                 use_pca_for_distance=True,
                 pca_n_components='var95',
                 random_state=42,
                 **kwargs):
        super().__init__(n_neighbors=n_neighbors, weights=weights, metric=metric, **kwargs)
        self.distance_features = distance_features
        self.feature_weights = feature_weights
        self.robust_scale_in_distance = robust_scale_in_distance
        self.use_pca_for_distance = use_pca_for_distance
        self.pca_n_components = pca_n_components
        self.random_state = random_state
        self._distance_idx_ = None
        self._median_ = None
        self._mad_ = None
        self._pca_ = None

    def _select_distance_matrix(self, X):
        Xd = X
        if self._distance_idx_ is not None:
            Xd = X[:, self._distance_idx_]

        # robust scaling
        if self.robust_scale_in_distance:
            med = np.nanmedian(Xd, axis=0)
            mad = np.nanmedian(np.abs(Xd - med), axis=0)
            mad = np.where(mad < 1e-9, 1.0, mad)
            Xd = (Xd - med) / mad
            self._median_, self._mad_ = med, mad

        # weights
        if self.feature_weights is not None:
            w = np.asarray(self.feature_weights)
            if w.ndim == 1:
                Xd = Xd * w.reshape(1, -1)

        # PCA for distance only
        if self.use_pca_for_distance:
            Xd_tmp = Xd.copy()
            col_means = np.nanmean(Xd_tmp, axis=0)
            inds = np.where(np.isnan(Xd_tmp))
            Xd_tmp[inds] = np.take(col_means, inds[1])

            if self.pca_n_components == 'var95':
                pca = PCA(n_components=0.95, random_state=self.random_state)
            else:
                pca = PCA(n_components=self.pca_n_components, random_state=self.random_state)
            Xd_proj = pca.fit_transform(Xd_tmp)
            self._pca_ = pca
            return Xd_proj
        return Xd

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        if hasattr(self, 'feature_names_in_') and self.feature_names_in_ is not None:
            name_to_idx = {n: i for i, n in enumerate(self.feature_names_in_)}
        else:

            name_to_idx = None

        if self.distance_features is not None:
            if name_to_idx is not None and isinstance(self.distance_features, (list, tuple)) and \
               all(isinstance(c, str) for c in self.distance_features):
                self._distance_idx_ = np.array([name_to_idx[c] for c in self.distance_features if c in name_to_idx], dtype=int)
            else:

                try:
                    self._distance_idx_ = np.array(self.distance_features, dtype=int)
                except Exception:
                    self._distance_idx_ = None
        else:
            self._distance_idx_ = None

        _ = self._select_distance_matrix(X)  # 缓存标准化/PCA 参数
        return super().fit(X, y)

    def transform(self, X):

        from sklearn import metrics
        backup = metrics.pairwise.pairwise_distances

        def patched_pairwise(A, **kw):
            X_arr = np.asarray(X, dtype=float)
            Xd = self._select_distance_matrix(X_arr)
            return backup(Xd, metric='euclidean')  

        try:
            metrics.pairwise.pairwise_distances = patched_pairwise
            return super().transform(X)
        finally:
            metrics.pairwise.pairwise_distances = backup


class SerializableColumnTransformer(ColumnTransformer):


    def __init__(self, transformers, **kwargs):
        super().__init__(transformers, **kwargs)
        self.feature_names_ = None
        self.feature_name_to_index_ = None
        self._output_feature_names = None  
    def fit_transform(self, X, y=None, **fit_params):

        if hasattr(X, 'columns'):
            self.feature_names_ = X.columns.tolist()
            self.feature_name_to_index_ = {name: i for i, name in enumerate(self.feature_names_)}

        if y is None:
            Xt = super().fit_transform(X)
        else:
            Xt = super().fit_transform(X, y, **fit_params)


        self._output_feature_names = self._build_feature_names_out()
        return Xt

    def transform(self, X):
        Xt = super().transform(X)
        # 若未拟合过特征名，尝试构建
        if self._output_feature_names is None:
            self._output_feature_names = self._build_feature_names_out()
        return Xt

    def get_feature_names_out(self, input_features=None):
        if self._output_feature_names is None:
            self._output_feature_names = self._build_feature_names_out()
        return np.array(self._output_feature_names, dtype=object)

    def _build_feature_names_out(self):

        names = []
        for name, trans, cols in self.transformers_:
            if name == 'remainder' and trans == 'drop':
                continue

            col_names = []
            if isinstance(cols, (list, tuple, np.ndarray)):
                col_names = list(cols)
            elif hasattr(cols, 'tolist'):
                col_names = cols.tolist()
            else:
                # 其他选择器（如 slice），尽量恢复
                if isinstance(cols, slice) and self.feature_names_ is not None:
                    col_names = self.feature_names_[cols]
                else:
                    col_names = []

            # 尝试从 pipeline/变换器拿 get_feature_names_out
            out = None
            try:
                if isinstance(trans, Pipeline):
                    last = trans.steps[-1][1]
                    if hasattr(last, 'get_feature_names_out'):
                        out = list(last.get_feature_names_out(col_names))
                elif hasattr(trans, 'get_feature_names_out'):
                    out = list(trans.get_feature_names_out(col_names))
            except Exception:
                out = None

            if out is not None and len(out) == len(col_names):
                # 大多数数值管道：1->1
                pass
            else:
                # 回退：按块名生成前缀
                prefix = 'num'
                if name in ('cat',):
                    prefix = 'cat'
                elif name in ('mat', 'elec', 'heat', 'misc'):
                    prefix = name
                out = [f'{prefix}__{c}' for c in col_names]

            names.extend(out)
        return names


class MonitoredKNNImputer(KNNImputer):
    """保留：兼容历史模型的加载；新项目建议用 AdvancedKNNImputer"""
    def __init__(self, n_neighbors=5, **kwargs):
        super().__init__(n_neighbors=n_neighbors, **kwargs)
        self.feature_names_ = None
    def set_feature_names(self, feature_names):
        self.feature_names_ = feature_names
    def fit_transform(self, X, y=None):
        if hasattr(X, 'columns'):
            self.set_feature_names(X.columns)
        else:
            if self.feature_names_ is None:
                import warnings
                warnings.warn("Feature names not provided for numpy input. Use set_feature_names().")
                self.feature_names_ = [f"feature_{i}" for i in range(X.shape[1])]
        return super().fit_transform(X, y)
    def transform(self, X):
        return super().transform(X)


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'SerializableColumnTransformer':
            return SerializableColumnTransformer
        elif name == 'MonitoredKNNImputer':
            return MonitoredKNNImputer
        elif name == 'AdvancedKNNImputer':   
            return AdvancedKNNImputer
        return super().find_class(module, name)


def custom_load(file_path):
    """使用自定义 Unpickler 加载 pickle 文件"""
    with open(file_path, 'rb') as f:
        return CustomUnpickler(f).load()
