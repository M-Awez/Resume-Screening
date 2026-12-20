'''
In this file we are to follow the pipeline and clean the data
'''
import sys
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from log_code import setup_logging
logger = setup_logging('preprocess')

def cleaning(X_train , X_test):
    X_train = X_train.fillna("").astype(str).copy()
    X_test = X_test.fillna("").astype(str).copy()
    l = WordNetLemmatizer()
    try:
        for i in X_train.index:
            X_train.loc[i] = X_train.loc[i].lower()
            X_train.loc[i] = "".join([j for j in X_train.loc[i] if j not in string.punctuation])
            X_train.loc[i] = " ".join([l.lemmatize(j) for j in X_train.loc[i].split() if j not in stopwords.words("english")])
        logger.info(X_train.iloc[:11])
        for i in X_test.index:
            X_test.loc[i] = X_test.loc[i].lower()
            X_test.loc[i] = "".join([j for j in X_test.loc[i] if j not in string.punctuation])
            X_test.loc[i] = " ".join([l.lemmatize(j) for j in X_test.loc[i].split() if j not in stopwords.words("english")])
        logger.info(X_test.iloc[:11])
        logger.info("Cleaned data saved successfully")

        return X_train, X_test
        # return X_train, X_test
    except:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")