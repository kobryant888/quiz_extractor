import os
import base64
from openai import OpenAI
from pydantic import BaseModel
from typing import List

# 1. 定義嚴格的 Pydantic 資料結構，強制還原考卷格式
class QuestionPart1(BaseModel):
    id: int
    question_text: str  # 例如: "Laura has thousands of f________rs..."

class QuestionPart2(BaseModel):
    id: int
    question_text: str
    options: List[str]  # ["A flock", "B scale", "C recorder", "D jail"]

class CleanQuizSchema(BaseModel):
    title: str
    part1: List[QuestionPart1]
    part2: List[QuestionPart2]

# 初始化 OpenAI 戶端（會自動去讀環境變數 OPENAI_API_KEY）
client = OpenAI()

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

async def extract_clean_quiz(image_path: str) -> CleanQuizSchema:
    base64_image = encode_image(image_path)
    
    # 呼叫 OpenAI Vision API 並強制要求結構化 JSON 輸出
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",  # 辨識複雜曲率考卷建議用 gpt-4o；追求極高性價比可用 gpt-4o-mini
        messages=[
            {
                "role": "system",
                "content": "你是一位專門清除考卷手寫字跡的工程師。請嚴格執行冷啟動規則..." # 帶入我們整合的MD規格
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please transcribe this quiz image into a clean template based on the schema."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        response_format=CleanQuizSchema, # 👈 關鍵：強制 OpenAI 直出對齊好的資料體
    )
    
    return completion.choices[0].message.parsed