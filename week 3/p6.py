from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

Student="Exam preparation"
Job="Communication skills"
a=TfidfVectorizer()
b=a.fit_transform([Student,Job])
c=cosine_similarity(b[0],b[1])
print(c)