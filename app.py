import re
import datetime
from typing import Optional
import streamlit as st
import ollama
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
import io


COMMON_KEYWORDS_STOPWORDS = {
    "with", "from", "that", "this", "have", "will", "your",
    "using", "into", "over", "under", "such", "their", "they",
    "about", "within", "through",
}


def get_local_models() -> list[str]:
    try:
        response = ollama.list()
    except Exception:
        return ["llama3", "mistral", "llama3:8b"]

    models = response.get("models", [])
    names = [model.get("model") for model in models if model.get("model")]
    if names:
        return names

    return ["llama3", "mistral", "llama3:8b"]


def detect_job_industry(job_description: str, model_name: str) -> str:
    industry_prompt = f"""
Identify the job industry from the description below.
Return only the industry category in 1 to 3 words.
No explanation.

Job Description:
{job_description}
""".strip()

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": industry_prompt}],
            options={"temperature": 0},
        )
    except Exception:
        return "General"

    raw_industry = response["message"]["content"].strip()
    if not raw_industry:
        return "General"

    first_line = raw_industry.splitlines()[0]
    cleaned = re.sub(r"[^A-Za-z0-9/&\-\s]", "", first_line).strip()
    words = cleaned.split()
    if not words:
        return "General"

    return " ".join(words[:3])


def generate_output(
    resume_text: str,
    job_description: str,
    model_name: str,
    pro_mode: bool,
    job_industry: str,
) -> str:
    if pro_mode:
        prompt = f"""
You are a senior executive resume strategist.
Detected industry: {job_industry}

CRITICAL RULES:
- Do NOT invent metrics.
- Do NOT fabricate percentages.
- You may restructure formatting and reorder sections.
- Do NOT introduce technical skills that are not explicitly listed in the original resume.
- Do NOT imply proficiency in missing required skills.
- Do NOT change the candidate's professional identity.
- Do NOT rewrite the resume as if they already have missing required skills.
- If there is a major career mismatch, keep the resume truthful and suggest improvement through notes only.
- If the resume is not aligned with the job, maintain original career field and do not fabricate alignment.
- The cover letter must not claim proficiency in missing required skills.
- If there is a skill gap, acknowledge transferable strengths instead of claiming capability.
- STRICT RULES:
- Do NOT change employer names.
- Do NOT change job titles.
- Do NOT change employment dates.
- Do NOT insert the hiring company as past employer.
- Do NOT invent experience.
- Only improve structure and wording.
- Reorder sections for maximum ATS performance.
- Prioritize technical skills relevant to the job.
- Make language sharper and more competitive for the detected industry.

Return:

### Optimized Resume
Full rewritten resume content.

### Missing Technical Skills
Comma-separated list.

### Tailored Cover Letter
Strong, confident, strategic tone.

### Qualification Score
Score: XX%
Brief reasoning.

### ATS Simulation Notes
Provide 3 specific improvement suggestions based strictly on missing skills.
Do NOT rate alignment.
Do NOT estimate pass likelihood.

Resume:
{resume_text}

Job Description:
{job_description}
""".strip()
    else:
        prompt = f"""
You are a professional ATS resume writer.
Detected industry: {job_industry}

CRITICAL RULES:
- Do NOT invent metrics.
- Rewrite bullet points only.
- Keep original structure.
- Tailor wording emphasis for the detected industry.
- Do NOT introduce technical skills that are not explicitly listed in the original resume.
- Do NOT imply proficiency in missing required skills.
- Do NOT change the candidate's professional identity.
- Do NOT rewrite the resume as if they already have missing required skills.
- If there is a major career mismatch, keep the resume truthful and suggest improvement through notes only.
- If the resume is not aligned with the job, maintain original career field and do not fabricate alignment.
- The cover letter must not claim proficiency in missing required skills.
- If there is a skill gap, acknowledge transferable strengths instead of claiming capability.

Return:

### Optimized Resume
Rewritten bullet points only.

### Missing Technical Skills
Comma-separated list.

### Tailored Cover Letter
Professional and concise.

### Qualification Score
Score: XX%
Brief reasoning.

### ATS Simulation Notes
Provide 3 specific improvement suggestions based strictly on missing skills.
Do NOT rate alignment.
Do NOT estimate pass likelihood.

Resume:
{resume_text}

Job Description:
{job_description}
""".strip()

    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.4},
    )

    return response["message"]["content"]


def parse_skill_list(raw_text: str) -> set[str]:
    normalized_raw = re.sub(r"[\n;|]+", ",", raw_text)
    candidates = [skill.strip().lower() for skill in normalized_raw.split(",") if skill.strip()]

    cleaned_skills = set()
    skip_phrases = (
        "here are",
        "extracted from",
        "job description",
        "resume",
        "required technical skills",
        "technical skills and tools",
    )

    for skill in candidates:
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", skill).strip()
        cleaned = cleaned.strip(".:; ")
        if not cleaned:
            continue
        if any(phrase in cleaned for phrase in skip_phrases):
            continue
        cleaned_skills.add(cleaned)

    return cleaned_skills


def extract_required_skills(job_description: str) -> tuple[set[str], str]:
    skill_prompt = f"""
Extract ONLY the required technical skills and tools from this job description.
Return them as a comma-separated list.
Do not include soft skills.
Only include concrete skills like SQL, Python, Power BI, Excel, etc.

Job Description:
{job_description}
""".strip()

    skill_response = ollama.chat(
        model="llama3:8b",
        messages=[{"role": "user", "content": skill_prompt}],
        options={"temperature": 0},
    )

    job_skills_raw = skill_response["message"]["content"]
    job_skills = parse_skill_list(job_skills_raw)

    return job_skills, job_skills_raw


def extract_resume_skills(resume_text: str) -> tuple[set[str], str]:
    resume_skill_prompt = f"""
Extract ONLY technical skills and tools from this resume.
Return them as a comma-separated list.
Exclude soft skills.

Resume:
{resume_text}
""".strip()

    resume_skill_response = ollama.chat(
        model="llama3:8b",
        messages=[{"role": "user", "content": resume_skill_prompt}],
        options={"temperature": 0},
    )

    resume_skills_raw = resume_skill_response["message"]["content"]
    resume_skills = parse_skill_list(resume_skills_raw)
    return resume_skills, resume_skills_raw


def extract_keywords(text: str) -> set[str]:
    words = re.findall(r"\b[A-Za-z]{4,}\b", text.lower())
    return {word for word in words if word not in COMMON_KEYWORDS_STOPWORDS}


def keyword_gap_analysis(
    resume_text: str,
    job_description: str,
    job_skills: Optional[set[str]] = None,
    resume_skills: Optional[set[str]] = None,
) -> tuple[set[str], set[str], int]:
    if job_skills and resume_skills is not None:
        matched = resume_skills.intersection(job_skills)
        missing = job_skills.difference(resume_skills)
        keyword_score = int((len(matched) / len(job_skills)) * 100) if job_skills else 0
        return matched, missing, keyword_score

    if job_skills:
        normalized_skills = {skill.strip().lower() for skill in job_skills if skill.strip()}
        resume_text_lower = resume_text.lower()
        matched = {skill for skill in normalized_skills if skill in resume_text_lower}
        missing = normalized_skills.difference(matched)
        keyword_score = int((len(matched) / len(normalized_skills)) * 100) if normalized_skills else 0
        return matched, missing, keyword_score

    resume_keywords = extract_keywords(resume_text)
    job_keywords = extract_keywords(job_description)
    matched = resume_keywords.intersection(job_keywords)
    missing = job_keywords.difference(resume_keywords)
    keyword_score = int((len(matched) / len(job_keywords)) * 100) if job_keywords else 0

    return matched, missing, keyword_score


def extract_section(text: str, section_title: str) -> str:
    pattern = rf"###\s+{re.escape(section_title)}\s*(.*?)(?=\n###\s+|\Z)"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def generate_pdf(resume_text, cover_letter_text):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=LETTER)
    elements = []

    styles = getSampleStyleSheet()
    normal_style = styles["Normal"]

    elements.append(Paragraph("<b>Optimized Resume</b>", styles["Heading1"]))
    elements.append(Spacer(1, 12))

    for line in resume_text.split("\n"):
        elements.append(Paragraph(line, normal_style))
        elements.append(Spacer(1, 6))

    elements.append(PageBreak())

    elements.append(Paragraph("<b>Cover Letter</b>", styles["Heading1"]))
    elements.append(Spacer(1, 12))

    for line in cover_letter_text.split("\n"):
        elements.append(Paragraph(line, normal_style))
        elements.append(Spacer(1, 6))

    doc.build(elements)
    buffer.seek(0)
    return buffer


st.set_page_config(page_title="AI Resume Optimizer", layout="wide")

st.markdown("""
<style>
/* Background */
body {
    background: linear-gradient(135deg, #0f172a, #0b1120);
}

.block-container {
    padding-top: 2rem;
}

/* Card container */
.card {
    background-color: #111827;
    padding: 30px;
    border-radius: 16px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}

/* Section Titles */
.section-title {
    font-size: 24px;
    font-weight: 600;
    margin-bottom: 8px;
}

/* CTA Button */
div.stButton > button {
    background-color: #1f2937;
    color: white;
    font-size: 16px;
    padding: 12px 26px;
    border-radius: 10px;
    border: none;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #111827;
}

div[data-testid="stButton"] button[kind="primary"] {
    background-color: #2563EB;
    color: white;
    border: none;
    font-size: 18px;
    padding: 14px 28px;
}

div[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: #1d4ed8;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style='font-size: 54px; font-weight: 700; margin-bottom: 8px;'>
🚀 InterviewReady AI
</h1>
<p style='font-size: 22px; font-weight: 500; margin-bottom: 8px;'>
Turn your resume into an interview-ready application in 60 seconds.
</p>
<p style='opacity: 0.7; font-size: 16px; max-width: 700px;'>
Built for serious job seekers who want higher response rates — not just better formatting.
</p>
""", unsafe_allow_html=True)
pro_mode = st.toggle("Pro Mode (Unlimited + Advanced Features)")

if pro_mode:
    st.success("Pro Mode Active — Unlimited Optimizations Enabled")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<div class='section-title'>🚀 Upgrade to Pro</div>", unsafe_allow_html=True)
    st.markdown("Unlock unlimited optimizations and advanced resume restructuring.")
    st.markdown("### 💎 $12 One-Time Unlock")
    st.button("Upgrade to Pro")
    st.markdown('</div>', unsafe_allow_html=True)

if "usage_count" not in st.session_state:
    st.session_state.usage_count = 0
    st.session_state.last_reset = datetime.date.today()
if "history" not in st.session_state:
    st.session_state.history = []

today = datetime.date.today()

if st.session_state.last_reset != today:
    st.session_state.usage_count = 0
    st.session_state.last_reset = today

FREE_LIMIT = 3
remaining = max(0, FREE_LIMIT - st.session_state.usage_count)
if pro_mode:
    st.caption("Free uses remaining today: Unlimited (Pro Mode)")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🆓 Free Plan")
    st.markdown("3 Optimizations Daily")
    if remaining > 0:
        st.caption(f"Free uses remaining today: {remaining}")
    else:
        st.error("Free limit reached. Upgrade to Pro for unlimited access.")
    st.markdown('</div>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Model")
    available_models = get_local_models()
    default_model = "llama3:8b" if "llama3:8b" in available_models else (
        "llama3:latest" if "llama3:latest" in available_models else available_models[0]
    )
    default_index = available_models.index(default_model)
    model_choice = st.radio(
        "Choose generation mode",
        options=available_models,
        index=default_index,
        help="Pick an installed local model. Smaller models are usually faster.",
    )

st.markdown(
    "### How It Works\n\n"
    "1️⃣ Paste your resume  \n"
    "2️⃣ Add the job description  \n"
    "3️⃣ Generate your optimized, ATS-aligned application  \n"
    "4️⃣ Download and apply confidently"
)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("<div class='section-title'>📄 Optimize Your Application</div>", unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    resume = st.text_area("Paste Your Resume", height=300)

with col2:
    job_desc = st.text_area("Paste Job Description", height=300)
st.markdown('</div>', unsafe_allow_html=True)

can_optimize = pro_mode or st.session_state.usage_count < FREE_LIMIT
if can_optimize and st.button("Optimize Resume", type="primary"):
    if not resume.strip() or not job_desc.strip():
        st.error("Please paste both your resume and the job description.")
    else:
        with st.spinner("Optimizing with local model..."):
            try:
                job_industry = detect_job_industry(job_desc, model_choice)
                job_skills, _ = extract_required_skills(job_desc)
                resume_skills, _ = extract_resume_skills(resume)
                result = generate_output(resume, job_desc, model_choice, pro_mode, job_industry)

                model_score_match = re.search(r"Score\s*:\s*(\d+)", result, flags=re.IGNORECASE)
                if not model_score_match:
                    model_score_match = re.search(r"Qualification Score.*?(\d+)", result, flags=re.IGNORECASE | re.DOTALL)
                model_score = int(model_score_match.group(1)) if model_score_match else 0

                model_score = max(0, min(100, model_score))
            except Exception as exc:
                st.error(
                    "Could not generate output. Make sure Ollama is running and the model is installed.\n\n"
                    f"Error: {exc}"
                )
            else:
                if not pro_mode:
                    st.session_state.usage_count += 1

                matched, missing, keyword_score = keyword_gap_analysis(
                    resume,
                    job_desc,
                    job_skills,
                    resume_skills,
                )
                final_score = int((model_score * 0.7) + (keyword_score * 0.3))
                st.session_state.history.append(final_score)

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("## 🎯 ATS Match Score")
                st.metric(label="Overall Match", value=f"{final_score}%")
                st.caption("Match confidence progress")
                st.progress(final_score / 100)
                if final_score >= 85:
                    st.success("🔥 Strong Match — High Interview Potential")
                elif final_score >= 70:
                    st.info("✅ Solid Match — Minor Gaps Present")
                else:
                    st.warning("⚠️ Moderate Match — Optimization Recommended")

                st.caption(f"Model Evaluation Weight: {model_score}%")
                st.caption(f"Technical Skill Match: {keyword_score}%")
                st.caption(f"Detected Industry: {job_industry}")

                clean_result = result
                if keyword_score >= 75:
                    alignment = "Strong"
                    risk = "Low"
                    pass_likelihood = "High"
                elif keyword_score >= 40:
                    alignment = "Moderate"
                    risk = "Moderate"
                    pass_likelihood = "Medium"
                else:
                    alignment = "Weak"
                    risk = "High"
                    pass_likelihood = "Low"

                ats_notes = extract_section(clean_result, "ATS Simulation Notes")
                ats_notes = ats_notes.lstrip(":").strip()
                if not ats_notes:
                    missing_samples = list(sorted(missing))[:3]
                    if missing_samples:
                        notes = [f"- Add resume evidence for `{skill}`." for skill in missing_samples]
                        ats_notes = "\n".join(notes)
                    else:
                        ats_notes = (
                            "- Highlight direct evidence of core tools in top bullets.\n"
                            "- Keep tool names consistent with the job description.\n"
                            "- Place technical stack near the top for ATS parsing."
                        )

                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown("<div class='section-title'>🧠 ATS Simulation Report</div>", unsafe_allow_html=True)
                st.markdown(f"**Keyword Coverage:** {keyword_score}%")
                st.markdown(f"**Hard Skill Alignment:** {alignment}")
                st.markdown(f"**Risk Level:** {risk}")
                st.markdown(f"**Estimated ATS Pass Likelihood:** {pass_likelihood}")
                st.markdown("### Improvement Notes")
                st.markdown(ats_notes)
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="card">', unsafe_allow_html=True)

                if len(st.session_state.history) > 1:
                    st.subheader("Optimization Trend")
                    st.line_chart(st.session_state.history)

                st.subheader("Technical Skill Analysis")
                st.write("**Matched Skills:**")
                st.write(", ".join(sorted(matched)) if matched else "None")
                st.write("**Missing Skills:**")
                st.write(", ".join(sorted(missing)) if missing else "None")

                optimized_section = extract_section(clean_result, "Optimized Resume")
                cover_letter_section = extract_section(clean_result, "Tailored Cover Letter")
                optimized_section = optimized_section.lstrip(":").strip()
                cover_letter_section = cover_letter_section.lstrip(":").strip()

                st.subheader("Optimized Resume")
                st.code(optimized_section)

                st.subheader("Tailored Cover Letter")
                st.code(cover_letter_section)

                download_content = f"""
=== OPTIMIZED RESUME ===

{optimized_section}

=== TAILORED COVER LETTER ===

{cover_letter_section}
"""

                st.download_button(
                    label="Download Optimized Content (.txt)",
                    data=download_content,
                    file_name="optimized_resume_package.txt",
                    mime="text/plain",
                )

                pdf_file = generate_pdf(optimized_section, cover_letter_section)

                st.download_button(
                    label="Download Resume + Cover Letter (PDF)",
                    data=pdf_file,
                    file_name="optimized_resume_package.pdf",
                    mime="application/pdf",
                )
                st.markdown('</div>', unsafe_allow_html=True)
