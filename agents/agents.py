from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from codeGenerator import codeGeneratorAgent
from hintGenerator import hintAgent
from randomCodeGenerator import randomCodeAgent
from AIinterviewPrep import interviewAgent
from InterviewFeedback import feedbackAgent
from languageGusser import langGusserAgent
from convertCodeLanguage import codeLanguageConvertorAgent
from findBugsInCode import bugFinderAgent

from pydantic import BaseModel
from typing import List

import subprocess
import json
import re
import uuid

app = FastAPI()

origins = [
    "http://localhost:5173"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Pydantic Models
# =========================

class CodeResponseModel(BaseModel):
    question: str
    language: str = "Python"


class HintResponseModel(BaseModel):
    question: str


class RandomCodeGenerator(BaseModel):
    topic: str


class InterviewPrepModel(BaseModel):
    role: str
    user_preference: str


class VoiceInterviewerModel(BaseModel):
    question: str


class FeedbackInterviewModel(BaseModel):
    questions: List[str]
    answers: List[str]


class DetechLanguageModel(BaseModel):
    code: str


class CodeConvertorModel(BaseModel):
    code: str
    language: str


class BugDetectionModel(BaseModel):
    code: str
    language: str


# =========================
# Generate Code
# =========================

@app.post('/agent/generateCode')
async def agent1(msg: CodeResponseModel):

    response = codeGeneratorAgent.invoke({
        "question": msg.question,
        "language": msg.language
    })

    return {
        "response": response
    }


# =========================
# Generate Hint
# =========================

@app.post('/agent/generateHint')
async def agent2(msg: HintResponseModel):

    response = hintAgent.invoke({
        "question": msg.question
    })

    return {
        "response": response
    }


# =========================
# Random Code Question
# =========================

@app.post('/agent/randomCode')
async def agent3(msg: RandomCodeGenerator):

    response = randomCodeAgent.invoke({
        "topic": msg.topic
    })

    return {
        "response": response
    }


# =========================
# AI Interview Questions
# =========================

@app.post('/agent/ai-interview')
async def agent4(msg: InterviewPrepModel):

    response = interviewAgent.invoke({
        "role": msg.role,
        "user_preference": msg.user_preference
    })

    return {
        "response": response
    }


# =========================
# Voice Agent
# =========================

@app.post('/agent/question-voice')
def agent5(msg: VoiceInterviewerModel):

    question = msg.question.replace("/", ". ")

    MODEL_PATH = "voices/en_GB-alba-medium.onnx"
    
    output_file = f"temp_{uuid.uuid4()}.wav"

    cmd = [
        "piper/piper.exe",
        "--model",
        MODEL_PATH,
        "--output_file",
        output_file
    ]

    process = subprocess.run(
        cmd,
        input=question.encode("utf-8"),
        capture_output=True
    )

    if process.returncode != 0:
        raise RuntimeError(
            f"Piper failed: {process.stderr.decode()}"
        )

    return FileResponse(
        output_file,
        media_type="audio/wav",
        filename="speech.wav"
    )


# =========================
# Interview Feedback
# =========================

@app.post('/agent/interview-feedback')
async def agent6(msg: FeedbackInterviewModel):

    try:

        questions = msg.questions
        answers = msg.answers

        agent_response = feedbackAgent.invoke({
            "questions": questions,
            "answers": answers
        })

        cleaned = re.sub(
            r"^```(json)?",
            "",
            agent_response.strip(),
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"```$",
            "",
            cleaned.strip()
        )

        response = json.loads(cleaned)

        return {
            "feedback": response["feedback"],
            "score": int(response["score"]),
            "recommendations": response["recommendations"]
        }

    except Exception as e:

        print(e)

        return {
            "error": "Some error occurred while generating feedback!"
        }


# =========================
# Language Detector
# =========================

@app.post('/agent/language-detector')
async def agent7(msg: DetechLanguageModel):

    try:

        language = langGusserAgent.invoke({
            "code": msg.code
        })

        return {
            "predicted_language": language
        }

    except Exception:

        return {
            "predicted_language": "Unknown"
        }


# =========================
# Code Converter
# =========================

@app.post('/agent/converted-code')
async def agent8(msg: CodeConvertorModel):

    try:

        convertedCode = codeLanguageConvertorAgent.invoke({
            "code": msg.code,
            "language": msg.language
        })

        return {
            "response": convertedCode
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# =========================
# Bug Detector
# =========================

@app.post('/agent/detect-bug')
async def agent9(msg: BugDetectionModel):

    try:

        allBugs = bugFinderAgent.invoke({
            "code": msg.code,
            "language": msg.language
        })

        cleaned = re.sub(
            r"^```(json)?",
            "",
            allBugs.strip(),
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"```$",
            "",
            cleaned.strip()
        )

        response = json.loads(cleaned)

        return {
            "response": response
        }

    except Exception as e:

        return {
            "error": str(e)
        }