from openai import OpenAI
from dotenv import load_dotenv
import requests

load_dotenv()

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

def get_weather(city: str):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url)

    if response.status_code == 200:
        return f"The weather in {city} is {response.text}"
    
    return "Something went wrong"


def main():
    user_query = input("> ")
    
    response = client.chat.completions.create(
        model="llama3:latest",
        messages=[
            { "role": "user", "content": user_query }
        ]
    )

    print(f"🤖: {response.choices[0].message.content}")

print(get_weather("goa"))