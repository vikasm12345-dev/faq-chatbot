from flask import Flask, render_template, request, jsonify
from chatbot import FAQChatbot
import webbrowser
import threading
import os

app = Flask(__name__)
chatbot = FAQChatbot()


@app.route('/')
def home():
    """Render the chat UI"""
    return render_template('index.html')


@app.route('/get_response', methods=['POST'])
def get_bot_response():
    """API endpoint to get chatbot response"""
    data = request.get_json()
    user_message = data.get('message', '')

    answer, score, matched_question = chatbot.get_response(user_message)

    response = {
        'answer': answer,
        'confidence': f"{score * 100:.1f}%",
        'matched_question': matched_question
    }

    return jsonify(response)


@app.route('/get_faqs', methods=['GET'])
def get_faqs():
    """API endpoint to get all FAQ questions"""
    questions = [faq['question'] for faq in chatbot.faqs]
    return jsonify({'questions': questions})


def open_browser():
    """Automatically open the chatbot in the default browser"""
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == '__main__':
    print("\n🚀 Starting FAQ Chatbot Web Server...")
    print("📍 Opening browser at: http://127.0.0.1:5000\n")

    # Only open the browser on the first run (not on Flask auto-reload)
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        threading.Timer(1.5, open_browser).start()

    app.run(debug=True)