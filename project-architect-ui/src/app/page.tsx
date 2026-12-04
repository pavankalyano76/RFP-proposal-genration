// src/app/page.tsx
'use client';

import React, { useRef, useState, useEffect } from 'react';
import { Upload, CheckCircle2 } from 'lucide-react';



interface JobStatus {
  progress: number;
  message: string;
  download_url?: string;
}

const HomePage = () => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus>({ progress: 0, message: 'Please upload an RFP to begin.' });
  const [isLoading, setIsLoading] = useState(false);

  const API_BASE_URL = 'http://127.0.0.1:8000';

  useEffect(() => {
    if (!jobId) return;

    const interval = setInterval(async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/get-status/${jobId}`);
        const data: JobStatus = await response.json();
        
        setStatus(data);

        if (data.progress === 100 || data.progress === -1) {
          clearInterval(interval);
          setIsLoading(false);
        }
      } catch (error) {
        console.error('Failed to fetch status:', error);
        setStatus({ progress: -1, message: 'Error: Could not connect to the server.' });
        clearInterval(interval);
        setIsLoading(false);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [jobId]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setStatus({ progress: 0, message: `File "${file.name}" selected. Ready to generate.`});
    }
  };

  const handleChooseFileClick = () => {
    fileInputRef.current?.click();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setStatus({ progress: 0, message: 'Please select a file first.' });
      return;
    }

    setIsLoading(true);
    setStatus({ progress: 0, message: 'Uploading RFP...' });

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(`${API_BASE_URL}/start-generation`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Failed to start the job.');
      }
      
      const data = await response.json();
      setJobId(data.job_id);
    } catch (error) {
      console.error('Submission error:', error);
      setStatus({ progress: -1, message: 'Error: Failed to start generation process.' });
      setIsLoading(false);
    }
  };

  return (
    <div className="relative min-h-screen w-full bg-gray-50 flex items-center justify-center p-4 pt-24">
      <header className="absolute top-8 left-8">
        <h1 className="text-2xl font-bold text-gray-800">DYCSI Architect</h1>
        <p className="text-gray-500">AI-Powered RFP Processing & Proposal Generation</p>
      </header>

      <main className="w-full max-w-3xl space-y-8">
        
        <form onSubmit={handleSubmit}>
          <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
            <p className="font-semibold text-gray-700 mb-4 flex items-center">
              <Upload className="w-5 h-5 mr-2 text-gray-500" />
              Upload RFP Document
            </p>

            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              className="hidden"
              accept=".pdf"
            />

            {/* --- MODIFIED SECTION --- */}
            <div className="border-2 border-dashed border-gray-300 rounded-lg text-center py-10">
              {selectedFile ? (
                // If a file is selected, show its name and a success icon
                <div className="px-4">
                  <CheckCircle2 className="w-10 h-10 mx-auto text-green-500 mb-3" />
                  <p className="font-semibold text-gray-800 break-words">{selectedFile.name}</p>
                  <p className="text-sm text-gray-500 mt-1">File is ready to be processed.</p>
                  <button
                    type="button"
                    onClick={handleChooseFileClick}
                    className="mt-4 bg-white border border-gray-300 text-gray-700 text-xs font-semibold py-1 px-3 rounded-md hover:bg-gray-50"
                  >
                    Change File
                  </button>
                </div>
              ) : (
                // If no file is selected, show the default upload message
                <div>
                  <Upload className="w-8 h-8 mx-auto text-gray-400 mb-2" />
                  <p className="font-semibold text-gray-700">Drop your RFP document here</p>
                  <p className="text-sm text-gray-500 mb-4">Supports PDF files up to 50MB</p>
                  <button
                    type="button"
                    onClick={handleChooseFileClick}
                    className="bg-white border border-gray-300 text-gray-700 text-sm font-semibold py-2 px-4 rounded-md hover:bg-gray-50"
                  >
                    Choose File
                  </button>
                </div>
              )}
            </div>
            {/* --- END OF MODIFIED SECTION --- */}

            <button
              type="submit"
              disabled={!selectedFile || isLoading}
              className="w-full mt-6 flex justify-center py-3 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:bg-gray-400 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500"
            >
              {isLoading ? status.message : 'Generate Proposal'}
            </button>
          </div>
        </form>

        {jobId && (
          <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
            <h2 className="text-lg font-semibold text-gray-700">Generation Progress</h2>
            <div className="w-full bg-gray-200 rounded-full h-4 mt-2">
              <div
                className={`h-4 rounded-full transition-all duration-500 ${status.progress === -1 ? 'bg-red-500' : 'bg-green-500'}`}
                style={{ width: `${status.progress > 0 ? status.progress : 100}%` }}
              ></div>
            </div>
            <p className="text-center text-sm text-gray-600 mt-2">{status.message}</p>
            {status.progress === 100 && status.download_url && (
              <a
                href={`${API_BASE_URL}${status.download_url}`}
                download
                className="mt-4 w-full block text-center py-3 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-green-600 hover:bg-green-700"
              >
                Download Proposal
              </a>
            )}
            {status.progress === -1 && (
              <p className="text-center text-red-600 font-semibold mt-4">An error occurred. Please check the backend console for details.</p>
            )}
          </div>
        )}
        
        <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
          <h2 className="font-semibold text-gray-800 mb-4">How It Works</h2>
          <div className="space-y-4">
            <div className="flex items-start">
              <div className="flex-shrink-0 w-8 h-8 bg-gray-800 text-white rounded-full flex items-center justify-center font-bold mr-4">1</div>
              <div>
                <h3 className="font-semibold text-gray-700">Parse Document</h3>
                <p className="text-gray-600">Extract and clean text from your RFP document</p>
              </div>
            </div>
            <div className="flex items-start">
              <div className="flex-shrink-0 w-8 h-8 bg-gray-800 text-white rounded-full flex items-center justify-center font-bold mr-4">2</div>
              <div>
                <h3 className="font-semibold text-gray-700">Extract Requirements</h3>
                <p className="text-gray-600">AI identifies atomic requirements from RFP sections</p>
              </div>
            </div>
            <div className="flex items-start">
              <div className="flex-shrink-0 w-8 h-8 bg-gray-800 text-white rounded-full flex items-center justify-center font-bold mr-4">3</div>
              <div>
                <h3 className="font-semibold text-gray-700">Generate Outline</h3>
                <p className="text-gray-600">AI architects a persuasive, client-centric outline</p>
              </div>
            </div>
            <div className="flex items-start">
              <div className="flex-shrink-0 w-8 h-8 bg-gray-800 text-white rounded-full flex items-center justify-center font-bold mr-4">4</div>
              <div>
                <h3 className="font-semibold text-gray-700">Write Content</h3>
                <p className="text-gray-600">RAG-powered content generation using knowledge base</p>
              </div>
            </div>
          </div>
        </div>

        <div className="bg-white p-6 rounded-lg border border-gray-200 shadow-sm">
          <h2 className="font-semibold text-gray-800 mb-4">Features</h2>
          <ul className="space-y-3">
            <li className="flex items-center text-gray-700">
              <CheckCircle2 className="w-5 h-5 mr-3 text-green-500" />
              AI-powered requirement extraction
            </li>
            <li className="flex items-center text-gray-700">
              <CheckCircle2 className="w-5 h-5 mr-3 text-green-500" />
              Intelligent content clustering
            </li>
            <li className="flex items-center text-gray-700">
              <CheckCircle2 className="w-5 h-5 mr-3 text-green-500" />
              RAG-enhanced writing
            </li>
            <li className="flex items-center text-gray-700">
              <CheckCircle2 className="w-5 h-5 mr-3 text-green-500" />
              Professional PDF output
            </li>
            <li className="flex items-center text-gray-700">
              <CheckCircle2 className="w-5 h-5 mr-3 text-green-500" />
              Real-time progress tracking
            </li>
          </ul>
        </div>

      </main>
    </div>
  );
};

export default HomePage;