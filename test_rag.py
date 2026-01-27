"""
Test script for RAG functionality
"""

import requests

BASE_URL = "http://localhost:8000"

def test_upload():
    """Test file upload."""
    print("Testing upload...")
    # Add your test file path here
    
def test_chat():
    """Test chat endpoint."""
    print("Testing chat...")
    response = requests.post(f"{BASE_URL}/chat/local", json={
        "workbook": "test.xlsx",
        "message": "What data is available?"
    })
    print(response.json())

def test_workbooks():
    """Test workbooks list."""
    print("Testing workbooks...")
    response = requests.get(f"{BASE_URL}/api/workbooks")
    print(response.json())

if __name__ == "__main__":
    test_workbooks()
    test_chat()
