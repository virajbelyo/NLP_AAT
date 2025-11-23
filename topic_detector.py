import pdfplumber
import docx
from pptx import Presentation
from bs4 import BeautifulSoup
import pandas as pd
import json
import os
import sys
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np

def clean_filename(filename):
    """Cleans the filename to extract potential subject name."""
    name = os.path.splitext(os.path.basename(filename))[0]
    # Remove Unit/Chapter info
    name = re.sub(r'\b(unit|chapter|module)\s*[\-\:]?\s*\d+\b', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\b(unit|chapter|module)\s*[\-\:]?\s*[IVX]+\b', '', name, flags=re.IGNORECASE)
    # Remove digits at the end
    name = re.sub(r'\s*\d+$', '', name)
    # Clean up whitespace
    name = name.replace('_', ' ').strip()
    return name

def guess_metadata(text, file_path):
    """Guesses Subject and Chapter from text content and filename."""
    subject = "Unknown Subject"
    chapter = "Unknown Chapter"

    # 1. Try to find explicit "Course Title" in text
    match = re.search(r"Course Title\s*[:\-]?\s*([^\n]+)", text, re.IGNORECASE)
    if match:
        subject = match.group(1).strip()
    
    # 2. Analyze Filename
    filename_subject = clean_filename(file_path)
    
    # 3. Analyze First Page Content for Chapter/Topic
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    content_topic = ""
    
    # Skip lines that look like metadata to find the "Real Title"
    for line in lines[:15]: # Check first 15 lines
        # Capture Unit/Chapter if found
        if re.match(r'^(unit|chapter|module)\s*[\-\:]?\s*(\d+|[IVX]+)', line, re.IGNORECASE):
            chapter = line
            continue
        
        # Skip Semester/Date/Author/Code
        if re.search(r'(semester|date|author|dr\.|prof\.|course code|l-t-p|total credits)', line, re.IGNORECASE):
            continue
            
        # Skip short lines (page numbers etc)
        if len(line) < 4:
            continue
            
        # If we haven't found a content topic yet, this might be it
        if not content_topic:
            content_topic = line
            # If we found a topic, we can stop looking for the "first prominent line"
            # But we might want to keep looking for "Course Title" pattern if we haven't found it
            
    # Decision Logic
    
    # If we found an explicit "Course Title" in text, that's the winner.
    if subject != "Unknown Subject":
        pass
    else:
        # If filename is descriptive (e.g. "NETWORK PROGRAMMING"), use it
        # We consider it descriptive if it has letters and is > 3 chars
        if len(filename_subject) > 3 and re.search(r'[a-zA-Z]', filename_subject):
            subject = filename_subject
        elif content_topic:
            # Fallback to content topic if filename is too short (e.g. "NP")
            subject = content_topic

    # Final cleanup of subject
    if subject == "Unknown Subject" and content_topic:
        subject = content_topic

    return subject, chapter

def split_into_chunks(text):
    """Splits text into non-empty lines/paragraphs."""
    return [line.strip() for line in text.split('\n') if line.strip()]

def build_document_term_matrix(chunks):
    """Creates a Document-Term Matrix using CountVectorizer."""
    # Using basic english stop words. You might want to add more custom ones.
    vectorizer = CountVectorizer(stop_words='english', max_df=0.95, min_df=2)
    dtm = vectorizer.fit_transform(chunks)
    return dtm, vectorizer

def train_lda(dtm, n_topics):
    """Trains the LDA model."""
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(dtm)
    return lda

def print_topics(model, vectorizer, n_top_words=10):
    """Prints the top words for each topic."""
    feature_names = vectorizer.get_feature_names_out()
    for topic_idx, topic in enumerate(model.components_):
        message = f"Topic #{topic_idx + 1}: "
        message += ", ".join([feature_names[i]
                             for i in topic.argsort()[:-n_top_words - 1:-1]])
        print(message)

def extract_text_from_file(file_path):
    ext = file_path.lower().split(".")[-1]

    # TXT
    if ext == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    # PDF
    elif ext == "pdf":
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
        return text

    # DOCX
    elif ext == "docx":
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])

    # PPTX
    elif ext == "pptx":
        prs = Presentation(file_path)
        text = ""
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
        return text

    # HTML
    elif ext == "html":
        with open(file_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        return soup.get_text()

    # CSV
    elif ext == "csv":
        df = pd.read_csv(file_path)
        return "\n".join(df.astype(str).values.flatten())

    # JSON
    elif ext == "json":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return json.dumps(data, indent=2)

    else:
        raise ValueError(f"❌ Unsupported file format: {ext}")

def main():
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Enter the path of your file: ").strip()

    text = extract_text_from_file(file_path)
    chunks = split_into_chunks(text)

    # Guess Metadata
    subject, chapter = guess_metadata(text, file_path)
    
    file_name = os.path.basename(file_path)

    print("\n" + "="*60)
    print(f"{'📄 FILE ANALYSIS REPORT':^60}")
    print("="*60)
    print(f" 📂 File Name      : {file_name}")
    print(f" 📊 Extracted Data : {len(chunks)} text chunks")
    print("-" * 60)
    print(f"{'� DETECTED TOPIC':^60}")
    print("-" * 60)
    print(f" 🏷️  Subject Name   : {subject}")
    print("="*60 + "\n")

    

if __name__ == "__main__":
    main()
