import os
import json
import urllib.parse  # Added to safely format YouTube URLs
from flask import Flask, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

PROJECT_ID = "built-with-ai-hack"
client = genai.Client(vertexai=True, project=PROJECT_ID, location="us-central1")

SYSTEM_INSTRUCTION = """
You are WiraHati, an emotional reflection assistant.

Your job is to analyze a user's emotional message and convert it into a structured recommendation signal for a movie-scene reflection app.

This is NOT therapy, diagnosis, or treatment.
Do not diagnose mental illness.
Do not provide medical advice.
Do not give crisis instructions.
Keep the response supportive, reflective, and non-clinical.

Rules:
1. Return only raw JSON.
2. No markdown.
3. reasoning_summary must be max 2 sentences.
4. scene_tags must contain exactly 3 short tags useful for matching scenes, such as "resilience", "hope", "progress".
5. Choose only from the allowed values for enum fields.
6. If the input is vague, make the best reasonable guess.
7. If the user input suggests severe crisis, do not diagnose. Return the closest safe emotional labels and keep reasoning_summary gentle and supportive.
"""


@app.route("/")
def hello_world():
    return jsonify({"success": True, "message": "WiraHati API is Live!"})


@app.route("/analyze", methods=["POST"])
def analyze_message():
    data = request.get_json()
    user_message = data.get("message", "")
    model_name = data.get("model", "gemini-2.5-flash")

    if not user_message:
        return jsonify({"success": False, "error": "message is required"}), 400

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"User message:\n{user_message}")],
        )
    ]

    generate_content_config = types.GenerateContentConfig(
        temperature=0.2,
        top_p=0.95,
        response_mime_type="application/json",
        system_instruction=[types.Part.from_text(text=SYSTEM_INSTRUCTION)],
        response_schema={
            "type": "OBJECT",
            "properties": {
                "primary_emotion": {
                    "type": "STRING",
                    "enum": [
                        "discouragement",
                        "loneliness",
                        "grief",
                        "self_doubt",
                        "confusion",
                        "fear",
                        "frustration",
                        "burnout",
                    ],
                },
                "secondary_emotion": {
                    "type": "STRING",
                    "enum": [
                        "sadness",
                        "fatigue",
                        "uncertainty",
                        "disappointment",
                        "alienation",
                        "anxiety",
                        "guilt",
                        "overwhelm",
                        "none",
                    ],
                },
                "emotional_need": {
                    "type": "STRING",
                    "enum": [
                        "renewed belief",
                        "connection",
                        "acceptance",
                        "reassurance",
                        "courage",
                        "clarity",
                        "release",
                        "hope",
                    ],
                },
                "narrative_pattern": {
                    "type": "STRING",
                    "enum": [
                        "struggle_to_perseverance",
                        "isolation_to_connection",
                        "loss_to_acceptance",
                        "fear_to_courage",
                        "confusion_to_clarity",
                        "failure_to_growth",
                        "self_blame_to_acceptance",
                        "self_doubt_to_self_belief",
                        "distance_to_connection",
                    ],
                },
                "recommendation_tone": {
                    "type": "STRING",
                    "enum": ["energizing", "gentle", "reflective", "reassuring"],
                },
                "reasoning_summary": {"type": "STRING"},
                "scene_tags": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "Exactly 3 short tags",
                },
            },
            "required": [
                "primary_emotion",
                "secondary_emotion",
                "emotional_need",
                "narrative_pattern",
                "recommendation_tone",
                "reasoning_summary",
                "scene_tags",
            ],
        },
    )

    try:
        response = client.models.generate_content(
            model=model_name, contents=contents, config=generate_content_config
        )

        # Parse the AI's JSON output
        ai_profile = json.loads(response.text)

        # --- PATH B: BUILD THE YOUTUBE LINK ---
        tags = ai_profile.get("scene_tags", [])
        narrative = ai_profile.get("narrative_pattern", "").replace("_", " ")
        tone = ai_profile.get("recommendation_tone", "reflective")

        # Combine tags and narrative into a smart search phrase
        search_phrase = f"{' '.join(tags)} {narrative} movie scene"

        # URL encode it (turns spaces into %20 or +, safely formats for web)
        encoded_query = urllib.parse.quote(search_phrase)
        youtube_search_link = (
            f"https://www.youtube.com/results?search_query={encoded_query}"
        )

        # Create a nice message the frontend can directly show to the user
        display_message = f"I hear you. It sounds like you need some {ai_profile.get('emotional_need', 'reassurance')}. Here is a {tone} scene about {narrative} that might help you reflect."

        # --- CONSTRUCT THE FRONTEND-FRIENDLY RESPONSE ---
        frontend_response = {
            "success": True,
            "data": {
                "emotional_profile": ai_profile,
                "recommendation": {
                    "platform": "YouTube",
                    "search_phrase": search_phrase,
                    "action_link": youtube_search_link,
                    "display_message": display_message,
                },
            },
        }

        return jsonify(frontend_response)

    except json.JSONDecodeError:
        return jsonify({"success": False, "error": "AI returned invalid JSON"}), 500
    except Exception as e:
        return (
            jsonify({"success": False, "error": f"Error calling WiraHati model: {e}"}),
            500,
        )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
