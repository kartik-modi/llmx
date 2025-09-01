import requests
import sys
import time
import json
from datetime import datetime

class LLMWorkshopAPITester:
    def __init__(self, base_url="https://llm-workshop-4.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.project_id = None
        self.job_id = None
        self.model_id = None

    def log_test(self, name, success, details=""):
        """Log test results"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED {details}")
        else:
            print(f"❌ {name} - FAILED {details}")
        return success

    def test_api_root(self):
        """Test API root endpoint"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=10)
            success = response.status_code == 200
            details = f"Status: {response.status_code}"
            if success:
                data = response.json()
                details += f", Response: {data}"
            return self.log_test("API Root", success, details)
        except Exception as e:
            return self.log_test("API Root", False, f"Error: {str(e)}")

    def test_pipeline_validate_invalid(self):
        """Test pipeline validation with only Data node (should be invalid)"""
        try:
            payload = {
                "nodes": [{"id": "data1", "type": "data", "params": {"name": "test"}}],
                "edges": []
            }
            response = requests.post(f"{self.api_url}/pipeline/validate", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                # Should be invalid and have hints about Base Model and Fine-Tune
                expected_invalid = not data.get("valid", True)
                has_hints = len(data.get("hints", [])) > 0
                success = expected_invalid and has_hints
                details = f"Valid: {data.get('valid')}, Hints: {data.get('hints')}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Pipeline Validate (Invalid)", success, details)
        except Exception as e:
            return self.log_test("Pipeline Validate (Invalid)", False, f"Error: {str(e)}")

    def test_pipeline_validate_valid(self):
        """Test pipeline validation with complete linear pipeline"""
        try:
            nodes = [
                {"id": "data1", "type": "data", "params": {"name": "test_data"}},
                {"id": "base1", "type": "base_model", "params": {"name": "gpt-neo-mini"}},
                {"id": "tune1", "type": "fine_tune", "params": {"epochs": 5}}
            ]
            edges = [
                {"source": "data1", "target": "base1"},
                {"source": "base1", "target": "tune1"}
            ]
            payload = {"nodes": nodes, "edges": edges}
            
            response = requests.post(f"{self.api_url}/pipeline/validate", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                # Should be valid with no hints
                expected_valid = data.get("valid", False)
                no_hints = len(data.get("hints", [])) == 0
                success = expected_valid and no_hints
                details = f"Valid: {data.get('valid')}, Hints: {data.get('hints')}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Pipeline Validate (Valid)", success, details)
        except Exception as e:
            return self.log_test("Pipeline Validate (Valid)", False, f"Error: {str(e)}")

    def test_create_project(self):
        """Test project creation"""
        try:
            payload = {
                "name": f"Test Project {datetime.now().strftime('%H%M%S')}",
                "canvas": {
                    "nodes": [
                        {"id": "data1", "type": "data", "params": {"name": "test_data"}},
                        {"id": "base1", "type": "base_model", "params": {"name": "gpt-neo-mini"}},
                        {"id": "tune1", "type": "fine_tune", "params": {"epochs": 5}}
                    ],
                    "edges": [
                        {"source": "data1", "target": "base1"},
                        {"source": "base1", "target": "tune1"}
                    ],
                    "base_model": {"name": "gpt-neo-mini"}
                }
            }
            
            response = requests.post(f"{self.api_url}/projects", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                self.project_id = data.get("id")
                success = self.project_id is not None
                details = f"Project ID: {self.project_id}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Create Project", success, details)
        except Exception as e:
            return self.log_test("Create Project", False, f"Error: {str(e)}")

    def test_start_training_job(self):
        """Test starting a training job"""
        if not self.project_id:
            return self.log_test("Start Training Job", False, "No project ID available")
        
        try:
            payload = {"project_id": self.project_id}
            response = requests.post(f"{self.api_url}/training_jobs/start", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                self.job_id = data.get("id")
                success = self.job_id is not None
                details = f"Job ID: {self.job_id}, Status: {data.get('status')}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Start Training Job", success, details)
        except Exception as e:
            return self.log_test("Start Training Job", False, f"Error: {str(e)}")

    def test_poll_training_job(self):
        """Poll training job until completion (max 25 seconds)"""
        if not self.job_id:
            return self.log_test("Poll Training Job", False, "No job ID available")
        
        start_time = time.time()
        max_wait = 25
        
        try:
            while time.time() - start_time < max_wait:
                response = requests.get(f"{self.api_url}/training_jobs/{self.job_id}", timeout=10)
                if response.status_code != 200:
                    return self.log_test("Poll Training Job", False, f"Status: {response.status_code}")
                
                data = response.json()
                status = data.get("status")
                metrics = data.get("metrics", {})
                
                print(f"  Job status: {status}, Metrics: {metrics}")
                
                if status == "completed":
                    # Verify required fields
                    has_metrics = "epoch" in metrics and "loss" in metrics and "accuracy" in metrics
                    has_checkpoint = data.get("checkpoint_uri") is not None
                    has_model_id = data.get("model_id") is not None
                    
                    if has_model_id:
                        self.model_id = data.get("model_id")
                    
                    success = has_metrics and has_checkpoint and has_model_id
                    elapsed = time.time() - start_time
                    details = f"Completed in {elapsed:.1f}s, Model ID: {self.model_id}"
                    return self.log_test("Poll Training Job", success, details)
                
                elif status == "failed":
                    return self.log_test("Poll Training Job", False, "Job failed")
                
                time.sleep(1)
            
            # Timeout
            elapsed = time.time() - start_time
            return self.log_test("Poll Training Job", False, f"Timeout after {elapsed:.1f}s")
            
        except Exception as e:
            return self.log_test("Poll Training Job", False, f"Error: {str(e)}")

    def test_get_model(self):
        """Test getting model card"""
        if not self.model_id:
            return self.log_test("Get Model", False, "No model ID available")
        
        try:
            response = requests.get(f"{self.api_url}/models/{self.model_id}", timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                has_required_fields = all(field in data for field in ["id", "name", "base_model", "card_md"])
                success = has_required_fields
                details = f"Model: {data.get('name')}, Base: {data.get('base_model')}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Get Model", success, details)
        except Exception as e:
            return self.log_test("Get Model", False, f"Error: {str(e)}")

    def test_model_inference(self):
        """Test model inference"""
        if not self.model_id:
            return self.log_test("Model Inference", False, "No model ID available")
        
        try:
            payload = {"prompt": "ping"}
            response = requests.post(f"{self.api_url}/models/{self.model_id}/infer", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                has_text = "text" in data
                contains_simulated = "Simulated answer" in str(data.get("text", ""))
                success = has_text and contains_simulated
                details = f"Response contains 'Simulated answer': {contains_simulated}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("Model Inference", success, details)
        except Exception as e:
            return self.log_test("Model Inference", False, f"Error: {str(e)}")

    def test_ai_coach(self):
        """Test AI Coach endpoint"""
        try:
            payload = {
                "messages": [{"role": "user", "content": "tips?"}]
            }
            response = requests.post(f"{self.api_url}/ai/coach", json=payload, timeout=10)
            success = response.status_code == 200
            if success:
                data = response.json()
                has_content = "content" in data
                has_provider = "provider" in data
                is_fallback = data.get("provider") == "fallback"
                success = has_content and has_provider
                details = f"Provider: {data.get('provider')}, Has content: {has_content}"
            else:
                details = f"Status: {response.status_code}"
            return self.log_test("AI Coach", success, details)
        except Exception as e:
            return self.log_test("AI Coach", False, f"Error: {str(e)}")

    def run_all_tests(self):
        """Run all backend API tests"""
        print(f"🚀 Starting LLM Workshop API Tests")
        print(f"Backend URL: {self.base_url}")
        print(f"API URL: {self.api_url}")
        print("=" * 60)
        
        # Test sequence as specified in requirements
        self.test_api_root()
        self.test_pipeline_validate_invalid()
        self.test_pipeline_validate_valid()
        self.test_create_project()
        self.test_start_training_job()
        self.test_poll_training_job()
        self.test_get_model()
        self.test_model_inference()
        self.test_ai_coach()
        
        print("=" * 60)
        print(f"📊 Backend API Test Results: {self.tests_passed}/{self.tests_run} passed")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All backend tests passed!")
            return 0
        else:
            print("❌ Some backend tests failed!")
            return 1

def main():
    tester = LLMWorkshopAPITester()
    return tester.run_all_tests()

if __name__ == "__main__":
    sys.exit(main())