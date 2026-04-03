from fpdf import FPDF

# Complete output captured from the A100 Server execution
terminal_output = """
Qwen3.5-9B Autoencoder Interpretability Pipeline
================================================

best model!
Epoch 10 | Train Loss: 0.4779 | Val Loss: 0.4615
 -> Saving best model!
Epoch 15 | Train Loss: 0.4254 | Val Loss: 0.4180
 -> Saving best model!
Epoch 20 | Train Loss: 0.3947 | Val Loss: 0.3933
 -> Saving best model!
Training complete. Best Validation Loss: 0.3933089891839101

Interpreting Features...
Analyzing top activating snippets for a target features...

--- Feature 10 Top Snippets ---
Value: 2.403 | Text: '150 troops sported green berets adorned with African'
Value: 1.848 | Text: ' 150 troops sported green berets adorned with'
Value: 1.552 | Text: ' planets formed...Dying Star Goes Out With a Ring A'
-> Auto-Interpreted Label: locations

--- Feature 42 Top Snippets ---
Value: 2.331 | Text: ' Windows\\developers, who disassembled SimCity, stepped'
Value: 0.183 | Text: ', income variability has increased massively, causing many Americans to feel'
Value: 0.174 | Text: ' rocks that start out as bubbles in volcanic or sedimentary rock'
-> Auto-Interpreted Label: science

--- Feature 100 Top Snippets ---
Value: 0.390 | Text: ' that linked the Inca Empire from present-day Colombia to central'
Value: 0.000 | Text: 'Wall St.'
Value: 0.000 | Text: 'Wall St. Bears Claw'
-> Auto-Interpreted Label: business

Feature Steering (Clamping Feature 42)
--------------------------------------
[Baseline] Generative output:
The recent advancements in machine learning have shown that humans are no longer the only ones capable of learning from experience. Machines have been shown to perform better than humans in some tasks and even be able to learn from their mistakes. In this book, the

[Clamped Feature 42 (Science Target)] Generative output:
The recent advancements in machine learning have shown that it can improve the accuracy and efficiency of various tasks, such as image recognition, natural language processing, and predictive modeling. However, there are still many challenges that need to be addressed to make machine learning

================================================
Process finished successfully. Processed a total of 110372 activations across 20 layers.
Check 'sae_metrics.png' for training graphs.
"""

class PDF(FPDF):
    def header(self):
        self.set_font('Courier', 'B', 14)
        self.cell(0, 10, 'A100 Server Execution Log - Assignment 4 DSI', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Courier', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

pdf = PDF()
pdf.add_page()
pdf.set_font('Courier', size=11)

# Write output line by line handling encoding/wrap
for line in terminal_output.strip().split('\n'):
    line = line.encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 6, line)

pdf.output('Terminal_Output_Proof.pdf')
print("Successfully generated Terminal_Output_Proof.pdf")
