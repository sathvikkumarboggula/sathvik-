import streamlit as st
from ibm_watson import AssistantV2
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from transformers import pipeline

# -------------------------------
# IBM Watson Assistant Setup
# -------------------------------
IBM_API_KEY = 'your_ibm_api_key'
IBM_URL = 'your_ibm_assistant_url'
ASSISTANT_ID = 'your_assistant_id'

authenticator = IAMAuthenticator(IBM_API_KEY)
assistant = AssistantV2(
    version='2021-06-14',
    authenticator=authenticator
)
assistant.set_service_url(IBM_URL)

# Create session
session_response = assistant.create_session(assistant_id=ASSISTANT_ID).get_result()
SESSION_ID = session_response['session_id']

# -------------------------------
# HuggingFace Pipeline (Optional)
# -------------------------------
summarizer = pipeline("summarization")

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("💬 Personal Finance Chatbot")
st.markdown("Ask me about **savings**, **taxes**, **budgeting**, or **investments**.")

user_type = st.radio("Select your user type:", ['Student', 'Professional'])

query = st.text_input("Enter your financial question")

if query:
    # -------------------------------
    # Adjust tone/complexity based on user type
    # -------------------------------
    def adjust_prompt_tone(text, user_type):
        if user_type == "Student":
            return "Explain like I'm a student: " + text
        else:
            return "Provide a professional financial explanation: " + text

    # Modified query for demographic adaptation
    modified_query = adjust_prompt_tone(query, user_type)

    # -------------------------------
    # Send Query to Watson Assistant
    # -------------------------------
    response = assistant.message(
        assistant_id=ASSISTANT_ID,
        session_id=SESSION_ID,
        input={'message_type': 'text', 'text': modified_query}
    ).get_result()

    # Watson's Response
    watson_output = response['output']['generic'][0]['text']
    st.subheader("💡 Watson's Response")
    st.write(watson_output)

    # -------------------------------
    # Optional: Summarize with HuggingFace
    # -------------------------------
    if st.checkbox("Summarize Response"):
        summary = summarizer(watson_output, max_length=50, min_length=20, do_sample=False)
        st.subheader("📝 Summary")
        st.write(summary[0]['summary_text'])

# -------------------------------
# Simulated Budget Summary Generator
# -------------------------------
if st.button("Generate My Budget Summary"):
    example_summary = """
    Monthly Income: $3000  
    Fixed Expenses: $1500 (Rent, Utilities, Insurance)  
    Variable Expenses: $700 (Food, Transport, Entertainment)  
    Savings: $500  
    Remaining: $300  
    Recommendation: Reduce entertainment by $100 to increase savings.
    """
    st.subheader("📊 Budget Summary")
    st.code(example_summary, language="markdown")
