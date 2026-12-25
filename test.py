from google import genai 
client = genai.Client()  # reads GEMINI_API_KEY 
reply = client.models.generate_content( 
model="gemini-3.5-flash", 
contents="Explain RAG in two lines.", 
) 
print(reply.text)