'''
In this file we are going to load the data and preprocess the data
'''
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix , accuracy_score
from imblearn.over_sampling import SMOTE
from preprocess import cleaning
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from imblearn.pipeline import Pipeline
from tfidf import tf
from scipy.sparse import issparse
from log_code import setup_logging
logger = setup_logging('main')
import warnings
warnings.filterwarnings("ignore")
class RESUME_SCREENING:
    def __init__(self):
        try:
            self.df = pd.read_csv('Z:\\ML Viharatech Projects\\Resume Screening (NLP Project)\\dataset\\Resumes_8_Categories.csv')
            logger.info(self.df.head())
            a = {}
            for i in range(len(self.df['Category'].unique())):
                a[self.df['Category'].unique()[i]] = i
            self.df['Category'] = self.df['Category'].map(a)
            logger.info(self.df.head())
            logger.info(self.df.isnull().sum())
            logger.info(self.df.dropna())
            self.X = self.df.iloc[: , 1]
            self.y = self.df.iloc[: , 0]
            self.X_train , self.X_test , self.y_train , self.y_test = train_test_split(self.X , self.y , test_size=0.2 , random_state=42)
            logger.info(f"X_train: {self.X_train.shape}")
            logger.info(f"y_train: {self.y_train.shape}")
            logger.info(f"X_test: {self.X_test.shape}")
            logger.info(f"y_test: {self.y_test.shape}")
            # logger.info(f"{self.y_test}")
        except:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")
    def preprocessing(self):
        try:
            self.X_train_clean , self.X_test_clean = cleaning(self.X_train , self.X_test)
        except:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def preprocess2(self):
        try:
            self.X_train_num, self.X_test_num, self.tf_obj = tf(self.X_train_clean,self.X_test_clean)
        except Exception:
            er_type, er_msg, er_line = sys.exc_info()
            logger.error(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def data_balancing(self):
        try:
            sm = SMOTE(random_state=42)
            logger.info(self.y_train.value_counts())
            self.X_train_fin , self.y_train_fin = sm.fit_resample(self.X_train_num , self.y_train)
            logger.info(self.y_train_fin.value_counts())
        except:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def scaling(self):
        try:
            self.sc = StandardScaler()
            self.X_train_sc = self.sc.fit_transform(self.X_train_fin)
            self.X_test_sc = self.sc.transform(self.X_test_num)
            logger.info(f"X_train_sc: {self.X_train_sc.shape}")
            logger.info(f"X_test_sc: {self.X_test_sc.shape}")
        except Exception:
            er_type, er_msg, er_line = sys.exc_info()
            logger.error(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def training(self):
        try:
            self.nb = GaussianNB(var_smoothing = np.float64(0.022122162910704492))
            self.nb.fit(self.X_train_sc, self.y_train_fin)
            train_prd = self.nb.predict(self.X_train_sc)
            test_prd = self.nb.predict(self.X_test_sc)
            logger.info(f"Training Accuracy: {accuracy_score(self.y_train_fin, train_prd)}")
            logger.info(f"Testing Accuracy: {accuracy_score(self.y_test, test_prd)}")

            with open('model.pkl', 'wb') as f:
                pickle.dump(self.nb, f)

            with open('scale.pkl', 'wb') as t:
                pickle.dump(self.sc, t)
        except Exception:
            er_type, er_msg, er_line = sys.exc_info()
            logger.error(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    # def hyperparameter_tuning(self):
    #     try:
    #         X_train = self.X_train_num
    #         X_test = self.X_test_num
    #         X_train = X_train.toarray()
    #         X_test = X_test.toarray()
    #         pipeline = Pipeline([
    #             ('smote', SMOTE(random_state=42)),
    #             ('scaler', StandardScaler()),
    #             ('nb', GaussianNB())
    #         ])
    #         param_grid = {'nb__var_smoothing': np.logspace(0, -12, 30)}
    #         grid = GridSearchCV(
    #             estimator=pipeline,
    #             param_grid=param_grid,
    #             cv=5,
    #             scoring='accuracy',
    #             n_jobs=-1,
    #             verbose=1
    #         )
    #         grid.fit(X_train, self.y_train)
    #         logger.info(f"Best Parameters: {grid.best_params_}")
    #         logger.info(f"Best CV Accuracy: {grid.best_score_ * 100:.2f}%")
    #         self.best_model = grid.best_estimator_
    #         train_prd = self.best_model.predict(X_train)
    #         test_prd = self.best_model.predict(X_test)
    #         logger.info(f"Training Accuracy: {accuracy_score(self.y_train, train_prd) * 100}")
    #         logger.info(f"Testing Accuracy: {accuracy_score(self.y_test, test_prd) * 100}")
    #         logger.info(f"Confusion Matrix:\n{confusion_matrix(self.y_test, test_prd)}")
    #         logger.info(f"Classification Report:\n{classification_report(self.y_test, test_prd, zero_division=0)})
    #     except Exception:
    #         er_type, er_msg, er_line = sys.exc_info()
    #         logger.error(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

if __name__ == '__main__':
    obj = RESUME_SCREENING()
    obj.preprocessing()
    obj.preprocess2()
    obj.data_balancing()
    obj.scaling()
    obj.training()
    # obj.hyperparameter_tuning()
