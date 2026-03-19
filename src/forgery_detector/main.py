from forgery_detector.forensics.ela import run_ela_analysis
from forgery_detector.forensics.embeddings import SimilarityChecker
from forgery_detector.extraction.donut import IDParser
import json

def analyze_document(image_path, template_path=None):
    # 1. Initialize Tools
    parser = IDParser()
    checker = SimilarityChecker()
    
    # 2. Run Analyses
    text_data = parser.extract(image_path)
    _, ela_score = run_ela_analysis(image_path)
    
    sim_score = 0
    if template_path:
        sim_score = checker.get_score(image_path, template_path)

    # 3. Reasoning Engine
    risk = "Low"
    reasons = []
    
    if ela_score > 60:
        risk = "High"
        reasons.append("High compression variance: possible digital text overlay.")
    if template_path and sim_score < 0.75:
        risk = "High"
        reasons.append("Layout mismatch: document does not follow official template.")

    # 4. Final Structured Report
    report = {
        "verdict": "SUSPICIOUS" if risk == "High" else "GENUINE",
        "scores": {
            "tamper_noise": round(ela_score, 2),
            "template_similarity": round(sim_score, 2)
        },
        "extracted_content": text_data,
        "flags": reasons
    }
    
    print(json.dumps(report, indent=4))

if __name__ == "__main__":
    # Example usage
    analyze_document("ID-UK.jpg", "official_template.jpg")