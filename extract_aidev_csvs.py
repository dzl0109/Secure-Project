import pandas as pd
import numpy as np
import re
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

class AIDevDataProcessor:
    def __init__(self):
        self.security_keywords = [
            'race', 'racy', 'buffer', 'overflow', 'stack', 'integer', 
            'signedness', 'underflow', 'improper', 'unauthenticated', 
            'gain access', 'permission', 'cross site', 'css', 'xss', 
            'denial service', 'dos', 'crash', 'deadlock', 'injection', 
            'request forgery', 'csrf', 'xsrf', 'forged', 'security', 
            'vulnerability', 'vulnerable', 'exploit', 'attack', 'bypass', 
            'backdoor', 'threat', 'expose', 'breach', 'violate', 'fatal', 
            'blacklist', 'overrun', 'insecure'
        ]
        
    def load_datasets(self):
        print("Loading datasets from HuggingFace...")
        try:
            self.all_pull_request = load_dataset("hao-li/AIDev", "all_pull_request")['train'].to_pandas()
            self.all_repository = load_dataset("hao-li/AIDev", "all_repository")['train'].to_pandas()
            self.pr_task_type = load_dataset("hao-li/AIDev", "pr_task_type")['train'].to_pandas()
            self.pr_commit_details = load_dataset("hao-li/AIDev", "pr_commit_details")['train'].to_pandas()
            print("Datasets loaded successfully!")
        except Exception as e:
            print(f"Error loading datasets: {e}")
            raise

    def save_csv_safe(self, df, filename):
        """Safe method to save CSV without line terminator issues"""
        try:
            df.to_csv(filename, index=False, encoding='utf-8')
        except TypeError:
            df.to_csv(filename, index=False, encoding='utf-8', lineterminator='\n')

    def task1(self):
        print("\n=== Task 1: Generating task1.csv ===")
        task1_data = self.all_pull_request[['title', 'id', 'agent', 'body', 'repo_id', 'repo_url']].copy()
        task1_data.columns = ['TITLE', 'ID', 'AGENTNAME', 'BODYSTRING', 'REPOID', 'REPOURL']
        self.save_csv_safe(task1_data, 'task1.csv')
        print(f"Task 1 completed: {len(task1_data)} rows saved to task1.csv")
        return task1_data

    def task2(self):
        print("\n=== Task 2: Generating task2.csv ===")
        task2_data = self.all_repository[['id', 'language', 'stars', 'url']].copy()
        task2_data.columns = ['REPOID', 'LANG', 'STARS', 'REPOURL']
        self.save_csv_safe(task2_data, 'task2.csv')
        print(f"Task 2 completed: {len(task2_data)} rows saved to task2.csv")
        return task2_data

    def task3(self):
        print("\n=== Task 3: Generating task3.csv ===")
        task3_data = self.pr_task_type[['id', 'title', 'reason', 'type', 'confidence']].copy()
        task3_data.columns = ['PRID', 'PRTITLE', 'PRREASON', 'PRTYPE', 'CONFIDENCE']
        self.save_csv_safe(task3_data, 'task3.csv')
        print(f"Task 3 completed: {len(task3_data)} rows saved to task3.csv")
        return task3_data

    def task4(self):
        print("\n=== Task 4: Generating task4.csv ===")
        task4_data = self.pr_commit_details[['pr_id', 'sha', 'message', 'filename', 'status', 
                                           'additions', 'deletions', 'changes', 'patch']].copy()
        task4_data.columns = ['PRID', 'PRSHA', 'PRCOMMITMESSAGE', 'PRFILE', 'PRSTATUS', 
                            'PRADDS', 'PRDELSS', 'PRCHANGECOUNT', 'PRDIFF']
        task4_data['PRDIFF'] = task4_data['PRDIFF'].apply(self.clean_special_characters)
        self.save_csv_safe(task4_data, 'task4.csv')
        print(f"Task 4 completed: {len(task4_data)} rows saved to task4.csv")
        return task4_data

    def clean_special_characters(self, text):
        if pd.isna(text) or text is None:
            return ""
        try:
            cleaned = re.sub(r'[^\x00-\x7F]+', ' ', str(text))
            cleaned = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', cleaned)
            return cleaned
        except:
            return ""

    def is_security_related(self, text):
        if pd.isna(text) or text is None:
            return 0
        try:
            text_lower = str(text).lower()
            for keyword in self.security_keywords:
                if keyword in text_lower:
                    return 1
            return 0
        except:
            return 0

    def task5(self, task1_data, task3_data):
        print("\n=== Task 5: Generating task5.csv ===")
        try:
            merged_data = pd.merge(
                task1_data[['ID', 'AGENTNAME', 'TITLE', 'BODYSTRING']],
                task3_data[['PRID', 'PRTYPE', 'CONFIDENCE']],
                left_on='ID',
                right_on='PRID',
                how='inner'
            )
            merged_data['SECURITY_TITLE'] = merged_data['TITLE'].apply(self.is_security_related)
            merged_data['SECURITY_BODY'] = merged_data['BODYSTRING'].apply(self.is_security_related)
            merged_data['SECURITY'] = ((merged_data['SECURITY_TITLE'] == 1) | (merged_data['SECURITY_BODY'] == 1)).astype(int)
            final_data = merged_data[['ID', 'AGENTNAME', 'PRTYPE', 'CONFIDENCE', 'SECURITY']].copy()
            final_data.columns = ['ID', 'AGENT', 'TYPE', 'CONFIDENCE', 'SECURITY']
            self.save_csv_safe(final_data, 'task5.csv')
            security_count = final_data['SECURITY'].sum()
            print(f"Task 5 completed: {len(final_data)} rows saved to task5.csv")
            return final_data
        except Exception as e:
            print(f"Error in Task 5: {e}")
            fallback_data = pd.DataFrame(columns=['ID', 'AGENT', 'TYPE', 'CONFIDENCE', 'SECURITY'])
            self.save_csv_safe(fallback_data, 'task5.csv')
            return fallback_data

    def run_all_tasks(self):
        try:
            self.load_datasets()
            task1_data = self.task1()
            self.task2()
            task3_data = self.task3()
            self.task4()
            self.task5(task1_data, task3_data)
            print("\n=== ALL TASKS COMPLETED SUCCESSFULLY ===")
            return True
        except Exception as e:
            print(f"Error occurred: {str(e)}")
            return False

def main():
    print("Starting AI Dev Data Processing...")
    processor = AIDevDataProcessor()
    success = processor.run_all_tasks()
    if success:
        print("\nAll tasks completed! Check the generated CSV files.")
    else:
        print("\nSome tasks failed. Please check the error messages above.")

if __name__ == "__main__":
    main()