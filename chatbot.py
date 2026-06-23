import json
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Built-in stopwords list (no need to download)
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
    'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's',
    't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd',
    'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
    "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren',
    "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


class FAQChatbot:
    def __init__(self, faq_file='faqs.json'):
        """Initialize the FAQ Chatbot"""
        self.faqs = self.load_faqs(faq_file)
        self.questions = [faq['question'] for faq in self.faqs]
        self.answers = [faq['answer'] for faq in self.faqs]

        # Preprocess all FAQ questions
        self.processed_questions = [self.preprocess(q) for q in self.questions]

        # Build TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)

        print(f"✅ Chatbot initialized with {len(self.faqs)} FAQs")

    def load_faqs(self, faq_file):
        """Load FAQs from JSON file"""
        try:
            with open(faq_file, 'r', encoding='utf-8') as file:
                data = json.load(file)
            return data['faqs']
        except FileNotFoundError:
            print(f"❌ Error: {faq_file} not found!")
            return []
        except json.JSONDecodeError:
            print(f"❌ Error: Invalid JSON in {faq_file}!")
            return []

    def simple_lemmatize(self, word):
        """
        Simple lemmatization without NLTK.
        Removes common suffixes to get base form of word.
        """
        if len(word) > 4:
            if word.endswith('ies'):
                return word[:-3] + 'y'
            elif word.endswith('es'):
                return word[:-2]
            elif word.endswith('s') and not word.endswith('ss'):
                return word[:-1]
            elif word.endswith('ing'):
                return word[:-3]
            elif word.endswith('ed'):
                return word[:-2]
            elif word.endswith('ly'):
                return word[:-2]
        return word

    def preprocess(self, text):
        """
        Preprocess text using simple NLP techniques:
        1. Convert to lowercase
        2. Remove punctuation
        3. Tokenize (split into words)
        4. Remove stopwords
        5. Simple lemmatization
        """
        # Step 1: Lowercase
        text = text.lower()

        # Step 2: Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))

        # Step 3: Tokenize using regex (split into words)
        tokens = re.findall(r'\b[a-z]+\b', text)

        # Step 4 & 5: Remove stopwords and lemmatize
        processed_tokens = [
            self.simple_lemmatize(token)
            for token in tokens
            if token not in STOPWORDS and len(token) > 1
        ]

        return ' '.join(processed_tokens)

    def get_response(self, user_input):
        """
        Match user question with the most similar FAQ
        using cosine similarity on TF-IDF vectors
        """
        if not user_input.strip():
            return "Please enter a question!", 0.0, ""

        # Preprocess the user input
        processed_input = self.preprocess(user_input)

        if not processed_input.strip():
            return "I couldn't understand your question. Could you please rephrase it?", 0.0, ""

        # Transform user input using the same vectorizer
        user_tfidf = self.vectorizer.transform([processed_input])

        # Calculate cosine similarity with all FAQ questions
        similarities = cosine_similarity(user_tfidf, self.tfidf_matrix).flatten()

        # Get the index of the most similar question
        best_match_index = similarities.argmax()
        best_score = similarities[best_match_index]

        # Set a threshold for matching
        THRESHOLD = 0.10

        if best_score >= THRESHOLD:
            matched_question = self.questions[best_match_index]
            answer = self.answers[best_match_index]
            return answer, round(best_score, 4), matched_question
        else:
            return (
                "I'm sorry, I don't have an answer to that question. "
                "Please try rephrasing your question or contact our support team "
                "at support@example.com for further assistance.",
                round(best_score, 4),
                ""
            )

    def run_console(self):
        """Run the chatbot in console/terminal mode"""
        print("\n" + "=" * 60)
        print("🤖  FAQ CHATBOT")
        print("=" * 60)
        print("Ask me anything! Type 'quit' or 'exit' to stop.")
        print("Type 'help' to see all available questions.\n")

        while True:
            user_input = input("You: ").strip()

            if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                print("\n🤖 Bot: Goodbye! Have a great day! 👋")
                break

            if user_input.lower() == 'help':
                print("\n🤖 Bot: Here are some topics I can help with:")
                for i, q in enumerate(self.questions, 1):
                    print(f"   {i}. {q}")
                print()
                continue

            answer, score, matched_q = self.get_response(user_input)

            print(f"\n🤖 Bot: {answer}")
            if matched_q:
                print(f"   📌 Matched: \"{matched_q}\"")
                print(f"   📊 Confidence: {score * 100:.1f}%")
            print()


# Run chatbot in terminal if this file is executed directly
if __name__ == "__main__":
    bot = FAQChatbot()
    bot.run_console()