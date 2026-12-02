import joblib

vec = joblib.load("classifier/tfidf_char.joblib")
lr = joblib.load("classifier/quality_lr.joblib")
names = vec.get_feature_names_out()
w = lr.coef_[0]
idx = w.argsort()
print("TOP POSITIVE (core):")
for i in idx[::-1][:25]:
    print(f"  {names[i]!r} +{w[i]:.2f}")
print("TOP NEGATIVE (junk):")
for i in idx[:25]:
    print(f"  {names[i]!r} {w[i]:.2f}")
print("feature count", len(names))
