import numpy as np
from scipy.linalg import khatri_rao  # allowed
# from sklearn.svm import LinearSVC
# from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import LogisticRegression
# import random

# You are allowed to import any submodules of sklearn that learn linear models e.g. sklearn.svm etc
# You are not allowed to use other libraries such as keras, tensorflow etc
# You are not allowed to use any scipy routine other than khatri_rao

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_fit, my_map, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here
# For example, functions to calculate next coordinate or step length

################################
# Non Editable Region Starting #
################################
def my_fit( X_train, y_train ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to train your models using training CRPs
	# X_train has 8 columns containing the challenge bits (or more)
	# y_train contains the values for responses
	
	# THE RETURNED MODEL SHOULD BE ONE VECTOR AND ONE BIAS TERM
	# If you do not wish to use a bias term, set it to 0
	# ------ YOUR CODE STARTS HERE ------
    # /////SVM\\\\\\\
    # feat = my_map(X_train)
    # clf = LinearSVC(penalty='l1', C=100, tol=1e-2, loss='squared_hinge')
    # clf.fit(feat, y_train)
    # w = clf.coef_.reshape(-1)
    # b = float(clf.intercept_[0])

    # //////Logistic Regression\\\\\\\
    # # limit training data to 2500 samples
    # if X_train.shape[0] > 2500:
    #     # take any 1500 samples
    #     idx = np.random.choice(X_train.shape[0], 2500, replace=False)
    #     X_train = X_train[idx, :]
    #     y_train = y_train[idx]
    feat = my_map(X_train)  # (n_samples, L*L)
    clf=LogisticRegression(penalty='l2', C=100, tol=1e-2, solver='liblinear')
    clf.fit(feat, y_train)  # fit the model
    w = clf.coef_.reshape(-1)  # (L*L,)
    b = float(clf.intercept_[0])  # (1,)

    # ///////SGDClassifier\\\\\\\
    # 1) map to feature space
    # feat = my_map(X_train)  # shape (n_samples, n_features)

    # # 2) stochastic linear classifier
    # #    - “log_loss” gives you logistic-loss (probabilistic outputs)
    # #    - “hinge” gives you a linear SVM
    # clf = SGDClassifier(
    #     loss='hinge',        # or 'hinge' for SVM
    #     max_iter=100,     # number of epochs
    #     tol=1e-3,          # stopping tolerance
    #     penalty='l2',      # L2 regularization
    #     alpha=1e-4,        # regularization strength
    #     # random_state=random.randint(1, 10000)
    # )
    # clf.fit(feat, y_train)

    # # 3) unpack model
    # w = clf.coef_.reshape(-1)        # (n_features,)
    # b = float(clf.intercept_[0])     # bias term
	# ------ YOUR CODE ENDS HERE ------
    return w, b


################################
# Non Editable Region Starting #
################################
def my_map(X):
################################
#  Non Editable Region Ending  #
################################

    # Use this method to create features.
	# It is likely that my_fit will internally call my_map to create features for train points

    # ------ YOUR CODE STARTS HERE ------
    # 1) bits → {+1, –1}
    d = 1.0 - 2.0 * X                          # (n_samples, n_bits)
    n_samples, n_bits = d.shape

    # 2) suffix products: for each position i, prod_{j=i..end} d_j
    suffix = np.cumprod(d[:, ::-1], axis=1)[:, ::-1]  # (n_samples, n_bits)

    # 3) khatri–rao on d with itself, then take upper‐triangular
    cross_d_all = khatri_rao(d.T, d.T).T            # (n_samples, n_bits*n_bits)
    ti_d, tj_d = np.triu_indices(n_bits, k=1)
    idx_d = ti_d * n_bits + tj_d
    cross_d = cross_d_all[:, idx_d]                   # (n_samples, n_bits*(n_bits-1)/2)

    # 4) khatri–rao on suffix with itself, then take upper‐triangular
    cross_s_all = khatri_rao(suffix.T, suffix.T).T  # (n_samples, n_bits*n_bits)
    ti_s, tj_s = np.triu_indices(n_bits, k=1)

    # 5) remove suffix[i] * suffix[i+1] and suffix[i] * suffix[i+2]
    mask = (tj_s != ti_s + 1) & (tj_s != ti_s + 2)
    ti_s = ti_s[mask]
    tj_s = tj_s[mask]

    idx_s = ti_s * n_bits + tj_s
    cross_s = cross_s_all[:, idx_s]                 # filtered cross‐terms

    # 6) final feature matrix: [d │ suffix │ cross_d │ cross_s]
    # out = np.hstack([d, suffix, cross_d, cross_s])
    out = np.hstack([d, suffix[:, :-2], cross_d, cross_s])
    # ------ YOUR CODE ENDS HERE ------

    return out





################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################

    # Use this method to invert a PUF linear model to get back delays
	# w is a single 65-dim vector (last dimension being the bias term)
	# The output should be four 64-dimensional vectors

    # ------ YOUR CODE STARTS HERE ------
    if len(w) != 65:
        raise ValueError("Model must be a length-65 array (64 weights + 1 bias).")

    w = np.asarray(w, dtype=float)
    b = w[64]

    # Initialize p and r as copies of alpha
    p = w[:64].copy()
    r = w[:64].copy()

    # Manually apply beta[63] = b only to index 63
    p[63] += b
    r[63] -= b

    # Compute shifts to ensure non-negativity
    t1 = max(0, -np.min(p))
    t2 = max(0, -np.min(r))

    if t1 > 0:
        p += t1
    if t2 > 0:
        r += t2

    # q and s are constant vectors of t1 and t2 respectively
    q = np.full(64, t1)
    s = np.full(64, t2)
    # ------ YOUR CODE ENDS HERE ------

    return p, q, r, s
