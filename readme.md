## Project description
This project has been created as an assignment for classes at Wrocław University of Science and Technology. The frontend and backend for the project can be found in separate repositories: <br>
 - frontend: https://github.com/Akip07/hiremind-frontend<br>
- backend: https://github.com/ceramic-vessel-developer/HireMind<br>
<br><br>
The goal of the project is to implement an AI-powered tool capable of measuring a candidate's resume match to a specified job offer.<br>
Various methods of ATS (Applicant Tracking System) have been implemented algorithmically based on the text exctract of a given resume and job offer.<br>
The resulting metrics are then passed to a large language model for a verbal summary of the results.<br>

## Setup Instructions

### The project relies on a connection to the Google Gemini API. In order for the code to work, the key needs to be set as an environment variable "GOOGLE_API_KEY". After that please remove the call to a set_google_api_key() in assistant.py so the placeholder exception is not triggered. <br>
The personal key can be generated in Google AI Studio.
