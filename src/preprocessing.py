"""
WHAT WE DID IN THIS: 
-> encoding fix
-> lowercase
-> contraction expansion
-> slang handling
-> negation handling
-> repeated characters
-> noise removal
-> stopwords
"""

import re
import nltk
from nltk.corpus import stopwords

def ensure_nltk_resources():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')

ensure_nltk_resources()


stop_words = set(stopwords.words('english'))


negations = {"not", "no", "never", "none", "neither", "nor", "nobody","nothing","nowhere","hardly","barely"}
important_words = {"do", "did", "does","have", "had","feel", "feeling","what", "why", "how"}
stop_words = stop_words - negations - important_words

#   These words will be replaced.
contractions = {
    "don't": "do not",
    "can't": "can not",
    "won't": "will not",
    "wouldn't":"would not",
    "couldn't":"could not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "didn't": "did not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "who's": "who is"
}

# These are slangs commonly used by people, specially we GENZs
slang_map = {
    "u": "you",
    "ur": "your",
    "im": "i am",
    "dont": "do not",
    "cant": "can not",
    "wont": "will not",
    "wouldnt":"would not",
    "couldnt":"could not",
    "idk": "i do not know",
    "btw": "by the way",
    "omg": "oh my god",
    "lol": "laugh",
    "thx": "thanks",
    "alot": "a lot",
    "cuz":"because",
    "coz":"because",
    "bc":"because",
    "bout":"about",
    "fr":"for real",
    "fk":"fuck",
    "fuk":"fuck",
    "gonna":"going to",
    "wanna":"want to",
    "smth":"something",
    "srsly":"seriously",
    "yr":"your",
    "wut":"what",
    "wat":"what",
    "sus":"suspicious",
    "rn":"right now",
    "rlly":"really",
    "ppl":"people",
    "plz":"please",
    "pls":"please",
    "pic":"picture",
    "ngl":"not gonna lie",

}


# This function will replace the words enlisted above for better cleaning
def expand_contractions(text):
    for word, full in contractions.items():
        text = re.sub(r'\b{}\b'.format(re.escape(word)), full, text)
    return text

def normalize_slang(text):
    words = text.split()
    words = [slang_map.get(word, word) for word in words]
    return " ".join(words)

# Some text in the dataset has scrapping issues or there is some encoding issues
def fix_encoding(text):
    try:
        text = text.encode('latin1').decode('utf-8')
    except Exception:
        pass
    return text


# This will shorten the words if some alphabets are repeated many times, like while expressing the emotion
def normalize_repeated_chars(text):
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def clean_text(text):
    text = fix_encoding(text)
    
    text = text.lower()
    
    text = text.replace("’", "'")
    text = expand_contractions(text)

    text = normalize_slang(text)

    text = normalize_repeated_chars(text)
    
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    return " ".join(words)


# TESTING........
# print(clean_text("I don't feel good"))
# # → do not feel good

# print(clean_text("I am not happy"))
# # → not happy

# print(clean_text("idk what to do"))
# # → i do not know what do

# print(clean_text("sooooo sad 😭"))
# # → soo sad

# print(clean_text("hiiiii i'm soo happyy"))


# if __name__ == "__main__":
#     print(clean_text("I don't feel good"))
#     print(clean_text("I am not happy"))
#     print(clean_text("idk what to do"))
#     print(clean_text("sooooo sad 😭"))