"""Gap-targeted distillation: compress a 7B teacher's reasoning into a 1.5B student
by mining the student's failures, distilling the teacher's verified solutions into them,
and proving the gain with a controlled ablation.

Stages (each runnable on its own so GPU memory is reclaimed between them):
    mine      find the problems the base student gets wrong
    traces    generate and verify the teacher's solutions to those problems
    train     distil the verified traces into the student
    evaluate  measure base vs distilled vs uniform-ablation
    cost      benchmark memory and decode throughput
"""
__version__ = "1.1.0"
