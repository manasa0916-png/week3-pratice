from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

M1="Good"
M2="One time watch"
a=TfidfVectorizer()
b=a.fit_transform([M1,M2])
c=cosine_similarity(b[0],b[1])
print(c)