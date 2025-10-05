
import pickle
import io
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer

class SerializableColumnTransformer(ColumnTransformer):

    def __init__(self, transformers, **kwargs):
        super().__init__(transformers, **kwargs)
        self.feature_names_ = None
        self.feature_name_to_index_ = None
        
    def fit_transform(self, X, y=None, **fit_params):

        

        if hasattr(X, 'columns'):
            self.feature_names_ = X.columns.tolist()
            self.feature_name_to_index_ = {name: i for i, name in enumerate(self.feature_names_)}
        
        if y is None:
            return super().fit_transform(X)
        
        # 运行标准的fit_transform过程
        X_transformed = super().fit_transform(X, y, **fit_params)
        
        return X_transformed


class MonitoredKNNImputer(KNNImputer):

    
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
                warnings.warn("Feature names not provided for numpy array input. Use set_feature_names() to set them.")

                self.feature_names_ = [f"feature_{i}" for i in range(X.shape[1])]
        

        X_imputed = super().fit_transform(X, y)
        return X_imputed
    
    def transform(self, X):

        X_transformed = super().transform(X)
        return X_transformed


class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'SerializableColumnTransformer':
            return SerializableColumnTransformer
        elif name == 'MonitoredKNNImputer':
            return MonitoredKNNImputer
        return super().find_class(module, name)


def custom_load(file_path):

    with open(file_path, 'rb') as f:
        return CustomUnpickler(f).load()