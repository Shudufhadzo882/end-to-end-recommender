from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
base = '/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src'
resp = w.jobs.submit(
    run_name='streaming-pipeline',
    tasks=[jobs.SubmitTask(task_key='streaming', notebook_task=jobs.NotebookTask(notebook_path=f'{base}/07_streaming_pipeline.py'))]
)
print(resp.run_id)
