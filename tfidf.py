'''
In this file we are going to convert text into
numerical features using TF-IDF.
'''

import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from log_code import setup_logging

logger = setup_logging('tfidf')


def tf(X_train, X_test):
    try:
        tf_obj = TfidfVectorizer()

        # Learn vocabulary and calculate IDF
        tf_obj.fit(X_train)

        # Convert training data into numerical features
        X_train_tf = tf_obj.transform(X_train).toarray()

        # Convert testing data into numerical features
        X_test_tf = tf_obj.transform(X_test).toarray()

        # Display vocabulary size
        logger.info(f"Vocabulary Size: {len(tf_obj.vocabulary_)}")

        # Display shapes
        logger.info(f"X_train_tf: {X_train_tf.shape}")
        logger.info(f"X_test_tf: {X_test_tf.shape}")

        return X_train_tf, X_test_tf, tf_obj

    except Exception:
        er_type, er_msg, er_line = sys.exc_info()
        logger.error(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")
        raise