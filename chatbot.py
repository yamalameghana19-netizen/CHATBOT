import nltk
from nltk.stem import WordNetLemmatizer
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
import random
import json
import pickle

nltk.download('punkt')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

# --------------------------
# VVIT University Intents (Based on Provided Data)
# --------------------------
intents = {
    "intents": [
        {
            "tag": "university_name",
            "patterns": ["What is the name of the university?", "University name?", "Which university is this?"],
            "responses": ["The name of the university is VVIT University."]
        },
        {
            "tag": "admission_modes",
            "patterns": ["What are the admission modes?", "How can I join?", "Modes of admission?"],
            "responses": ["The modes of admission are EAPCET 2025 and VVIITU 2025 (Management/Direct quota)."]
        },
        {
            "tag": "btech_cse_fee",
            "patterns": ["What is the fee for B.Tech CSE under EAPCET?", "CSE EAPCET fee?"],
            "responses": ["The fee for B.Tech CSE under EAPCET 2025 is ₹65,200."]
        },
        {
            "tag": "btech_cse_vviitu_fee",
            "patterns": ["What is the VVIITU fee for B.Tech academic fee for CSE?", "CSE Management quota fee?"],
            "responses": ["The VVIITU 2025 fee for B.Tech CSE is ₹1,80,000."]
        },
        {
            "tag": "btech_programs",
            "patterns": ["What B.Tech programs are offered?", "B.Tech courses?", "Available B.Tech branches?"],
            "responses": [
                "VVIT offers 11 B.Tech programs: CSE, CSE AI&ML, AI&DS, CSE AI, IT, IoT/Cybersecurity/Blockchain, CSE IoT, ECE, EEE, ME, CE."
            ]
        },
        {
            "tag": "fee_difference_cse_ai_ml",
            "patterns": ["What is the fee difference for CSE AI&ML?", "Difference in fee for CSE AI&ML?"],
            "responses": ["The fee difference is ₹1,14,800 between EAPCET and VVIITU quota for CSE AI&ML."]
        },
        {
            "tag": "mtech_programs",
            "patterns": ["What M.Tech programs are offered?", "M.Tech courses?"],
            "responses": ["There are 7 M.Tech programs including CSE, AI&ML, AI&DS, Embedded Systems, Power Electronics, Machine Design, and Structural Engineering."]
        },
        {
            "tag": "mtech_cse_fees",
            "patterns": ["What is the M.Tech CSE fee?", "Fee for M.Tech CSE?"],
            "responses": ["M.Tech CSE fee: ₹70,000 (EAPCET), ₹1,20,000 (VVIITU)."]
        },
        {
            "tag": "admission_fee",
            "patterns": ["What is the admission fee?", "Is there an admission fee?"],
            "responses": ["The admission fee is ₹10,000 (one-time, non-refundable)."]
        },
        {
            "tag": "book_bank_fee",
            "patterns": ["What is the book bank fee?", "Book fee for B.Tech?"],
            "responses": ["The book bank fee for B.Tech is ₹5,000 (one-time, non-refundable)."]
        },
        {
            "tag": "skill_development_fee",
            "patterns": ["Skill development fee?", "Is there a skill development fee?"],
            "responses": ["Yes, the skill development fee for B.Tech students is ₹10,000 per year."]
        },
        {
            "tag": "btech_scholarship_criteria",
            "patterns": ["Scholarship for 90 percent?", "Scholarship based on 12th marks?"],
            "responses": ["Students with 90% and above in Class 12 are eligible for a 50% scholarship."]
        },
        {
            "tag": "jee_main_scholarship",
            "patterns": ["JEE Main score for scholarship?", "JEE scholarship?"],
            "responses": ["90 percentile and above in JEE Main gets you a 50% scholarship."]
        },
        {
            "tag": "mtech_scholarship_criteria",
            "patterns": ["What is the M.Tech scholarship?", "M.Tech 50% scholarship criteria?"],
            "responses": ["50% M.Tech scholarship is given to students with 75% and above in B.Tech."]
        },
        {
            "tag": "hostel_fees",
            "patterns": ["What is the hostel fee?", "Hostel charges?", "AC hostel fee?"],
            "responses": [
                "4-sharing AC Hostel: ₹1,00,000/year. 8-sharing Hostel: ₹80,000/year. Fees are same for boys and girls, and hostel is on-campus."
            ]
        },
        {
            "tag": "quota_fee_difference",
            "patterns": ["Difference between EAPCET and VVIITU fee?", "Fee comparison between quotas?"],
            "responses": ["VVIITU (management) quota fees are approximately ₹1,14,800 higher than EAPCET quota fees for most B.Tech programs."]
        },
        {
            "tag": "btech_cse_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech CSE?", "B.Tech CSE cutoff"],
            "responses": [
                "The cutoff rank for B.Tech CSE at VVIT is:",
                "2024: 14033",
                "2023: 12789",
                "2022: 12445",
                "2021: 11466"
            ]
        },
        {
            "tag": "btech_ds_ai_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Data Science and Artificial Intelligence?", "B.Tech Data Science and Artificial Intelligence cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Data Science and Artificial Intelligence at VVIT is:",
                "2024: 18106",
                "2023: 17988",
                "2022: 15778",
                "2021: 11894"
            ]
        },
        {
            "tag": "btech_ai_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Artificial Intelligence?", "B.Tech Artificial Intelligence cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Artificial Intelligence at VVIT is:",
                "2024: 20302",
                "2023: 22495",
                "2022: 63872",
                "2021: 21202"
            ]
        },
        {
            "tag": "btech_it_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Information Technology?", "B.Tech Information Technology cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Information Technology at VVIT is:",
                "2024: 18291",
                "2023: 24159",
                "2022: 23786",
                "2021: 23211"
            ]
        },
        {
            "tag": "btech_ai_ml_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Artificial Intelligence and Machine Learning?", "B.Tech Artificial Intelligence and Machine Learning cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Artificial Intelligence and Machine Learning at VVIT is:",
                "2024: 25458",
                "2023: 21519",
                "2022: 16196",
                "2021: 12132"
            ]
        },
        {
            "tag": "btech_ece_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Electronics and Communication Engineering?", "B.Tech Electronics and Communication Engineering cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Electronics and Communication Engineering at VVIT is:",
                "2024: 25232",
                "2023: 24550",
                "2022: 28071",
                "2021: 20602"
            ]
        },
        {
            "tag": "btech_iot_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Internet of Things?", "B.Tech Internet of Things cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Internet of Things at VVIT is:",
                "2024: 25983",
                "2023: 24224",
                "2022: 20520",
                "2021: 15907"
            ]
        },
        {
            "tag": "btech_eee_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Electrical and Electronics Engineering?", "B.Tech Electrical and Electronics Engineering cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Electrical and Electronics Engineering at VVIT is:",
                "2024: 91451",
                "2023: 99115",
                "2022: 99074",
                "2021: 56758"
            ]
        },
        {
            "tag": "btech_civil_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Civil Engineering?", "B.Tech Civil Engineering cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Civil Engineering at VVIT is:",
                "2024: 142600",
                "2023: 141576",
                "2022: 113050",
                "2021: 61957"
            ]
        },
        {
            "tag": "btech_mech_cutoff",
            "patterns": ["What is the cutoff rank for B.Tech Mechanical Engineering?", "B.Tech Mechanical Engineering cutoff"],
            "responses": [
                "The cutoff rank for B.Tech Mechanical Engineering at VVIT is:",
                "2024: 163894",
                "2023: 147763",
                "2022: 116720",
                "2021: 116680"
            ]
        }

    ]
}

# --------------------------
# Preprocessing
# --------------------------
words = []
classes = []
documents = []
ignore_letters = ['?', '!', '.', ',']

for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_letters]
words = sorted(set(words))
classes = sorted(set(classes))

pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

# Create training data
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    word_patterns = [lemmatizer.lemmatize(w.lower()) for w in doc[0]]
    bag = [1 if w in word_patterns else 0 for w in words]
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training, dtype=object)
train_x = list(training[:, 0])
train_y = list(training[:, 1])

# --------------------------
# Model Building
# --------------------------
model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(train_y[0]), activation='softmax'))

sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1)
model.save("vvit_chatbot_model.h5")

# --------------------------
# Chat Functions
# --------------------------
from tensorflow.keras.models import load_model

model = load_model("vvit_chatbot_model.h5")
intents_data = intents
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    return [lemmatizer.lemmatize(word.lower()) for word in sentence_words]

def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [1 if w in sentence_words else 0 for w in words]
    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]))[0]
    results = [[i, r] for i, r in enumerate(res) if r > 0.25]
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

def get_response(intents_list):
    if not intents_list:
        return "I'm sorry, I didn't understand that. Could you please rephrase?"
    tag = intents_list[0]['intent']
    for intent in intents_data['intents']:
        if intent['tag'] == tag:
            if 'cutoff' in tag:
                return '\n'.join(intent['responses'])
            else:
                return random.choice(intent['responses'])
            
def chat():
    print("🤖 VVIT Chatbot is online! Type 'quit' to exit.")
    while True:
        message = input("You: ")
        if message.lower() == "quit":
            print("Bot: Thank you! Have a great day!")
            break
        intents_list = predict_class(message)
        response = get_response(intents_list)
        print("Bot:", response)

chat()