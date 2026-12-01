from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from itertools import combinations
import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.decomposition import LatentDirichletAllocation

nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")

#1 Load the csv-file and set quotechar as some columns begin and end with "
data = pd.read_csv("airfrance_tripadvisor_reviews.csv", sep=",", quotechar='"')
overview = pd.DataFrame(columns=["Column", "Data type", "No. of unique values", "No. of nan",
                                 "Average length"])

#2 Get the different values for each column and number of nan
for x in data.columns:
    new_row = [x, data[x].dtype, data[x].nunique(), data[x].isna().sum(),
               data[x].astype(str).str.len().mean()]
    overview.loc[len(overview)] = new_row
print(overview)

#3 Initialize lemmatizer
lemmatizer = WordNetLemmatizer()
#3 Define emtpy list pre-processed data
pre_processed = []
#3 Add custom stopwords and combine them with standard stopwords from NLTK
custom_stopwords = ["af", "airfrance", "air", "france"]
# Further often mentioned words but not used as they decrease the c_v value:
# "seat", "seats", "seating", "class", "economy", "great", "good", "flight", "service"
all_stopwords = set(stopwords.words("english")) | set(custom_stopwords)
#3 Preprocessing: lower case, remove special signs, tokenize and lemmatize without stopwords
for text in data["text"]:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in all_stopwords]
    pre_processed.append(" ".join(tokens))

#4 Initialize bag-of-words vectorizer, no stopwords as already applied in preprocessing
#4 In previous version also bi- and trigrams but disposed due to lack of additional information
bow_vectorizer = CountVectorizer(stop_words=None, ngram_range=(1, 1))
#4 Create bow-matrix with pre-processed data
bow_matrix = bow_vectorizer.fit_transform(pre_processed)
#4 Initialize and create tfidf-matrix with pre-processed data
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(pre_processed)
#4 print results of vectorization
print("Shape of BOW-matrix ", bow_matrix.shape, "and of TF-IDF matrix ", tfidf_matrix.shape)
row_bow = bow_matrix[0]
print("BOW values ", row_bow.data[:5])
row_tfidf = tfidf_matrix[0]
print("TF-IDF values", [float(round(x, 2)) for x in row_tfidf.data[:5]])

#6 Empty dataframe to store relevant results
#6 Word definition of different topics
topic_definition = pd.DataFrame(columns=["Method", "k topics", "Topic no.", "Topic definition"])
#6 Comparison of two topics and amount of overlapping words in topic definition
topic_overlap = pd.DataFrame(columns=["Method", "k topics", "1st topic", "2nd topic", "No. overlap words",
                                      "Overlapping words"])
#6 Average amount of overlapping words between the different topics and c_v score from gensim
quality_measure = pd.DataFrame(columns=["Method", "k topics", "Average overlap words", "coherence"])
#6 Extract the dominant topic and count how often a topic is assigned
dominant_topic = pd.DataFrame(columns=["Method", "k topics", "Dominant topic"])
topic_occurence = pd.DataFrame(columns=["Method", "k topics", "occurence"])

#6 Function to identify dominant topic and store it in dataframe dominant_topic
def get_dom_topic(method, k_topics, x):
    dom_topic = np.argmax(x, axis=1)
    values, counts = np.unique(dom_topic, return_counts=True)
    for counts in counts:
        topic_occurence.loc[len(topic_occurence)] = [method, k_topics, counts]
    for topic in dom_topic:
        dominant_topic.loc[len(dominant_topic)] = [method, k_topics, topic]

#6 Function to get the word definition of a topic and store it in dataframe topic_definition
def get_def_topic(comp_def, terms, method, k_topics):
    for topic_idx, component in enumerate(comp_def):
        top_words = [terms[i] for i in component.argsort()[-15:][::-1]]
        topic_definition.loc[len(topic_definition)] = [method, k_topics, topic_idx, top_words]

#6 Function to calculate the amount of overlapping words from to topics and store it in dataframe topic_overlap
def get_ovr_topic(method, k_topics):
    filter_topic = topic_definition.loc[(topic_definition["Method"] == method) &
                                        (topic_definition["k topics"] == k_topics), ["Topic definition"]]
    for x, y in combinations(range(len(filter_topic)), 2):
        words = set(filter_topic.iloc[x]["Topic definition"]) & set(filter_topic.iloc[y]["Topic definition"])
        amount = len(words)
        topic_overlap.loc[len(topic_overlap)] = [method, k_topics, x, y, amount, words]

#6 Calculate average amount of overlapping words & c_v score per method and n topics
def get_quality_measure(method, k_topics):
    filter_overlap = topic_overlap.loc[(topic_overlap["Method"] == method) &
                                        (topic_overlap["k topics"] == k_topics), "No. overlap words"]
    average = filter_overlap.mean(axis=0)
    topics = topic_definition.loc[(topic_definition["Method"] == method) &
                                  (topic_definition["k topics"] == k_topics), "Topic definition"]
    topics = topics.tolist()
    texts = [doc.split() for doc in pre_processed]
    dictionary = Dictionary(texts)
    coherence_model = CoherenceModel(topics=topics, texts=texts, dictionary=dictionary, coherence="c_v", processes=1)
    cv_score = coherence_model.get_coherence()
    quality_measure.loc[len(quality_measure)] = [method, k_topics, average, cv_score]

#5 Calculate LSA and LDA including quality measure for different amount of k topics
for k_topics in range(2,11):
    # LSA calculation
    lsa = TruncatedSVD(n_components=k_topics, random_state=42)
    x = lsa.fit_transform(tfidf_matrix)
    method = "LSA"
    # Get and store dominant topics
    get_dom_topic(method, k_topics, x)
    # Get the definition of the different topics
    terms = tfidf_vectorizer.get_feature_names_out()
    get_def_topic(lsa.components_, terms, method, k_topics)
    # Calculate quality measures
    get_ovr_topic(method, k_topics)
    get_quality_measure(method, k_topics)
    # LDA calculation
    method = "LDA"
    lda = LatentDirichletAllocation(n_components=k_topics, random_state=42, n_jobs=-1)
    x = lda.fit_transform(bow_matrix)
    # Get and store dominant topics
    get_dom_topic(method, k_topics, x)
    # Get the definition of the different topics
    terms = bow_vectorizer.get_feature_names_out()
    get_def_topic(lda.components_, terms, method, k_topics)
    # Calculate quality measures
    get_ovr_topic(method, k_topics)
    get_quality_measure(method, k_topics)

#6 Export all results to csv
topic_definition.to_csv("topic_definition.csv", index=False)
topic_overlap.to_csv("topic_overlap.csv", index=False)
dominant_topic.to_csv("dominant_topic.csv", index=False)
topic_occurence.to_csv("topic_occurence.csv", index=False)
quality_measure.to_csv("quality_measure.csv", index=False)