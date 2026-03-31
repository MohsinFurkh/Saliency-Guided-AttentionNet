"""
models.py
=========
All Keras model definitions for the SGAN project:

  - build_grad_cam_model()              — frozen MobileNetV2 for Grad-CAM
  - AdaptiveAttentionIntegrationBlock   — Section 3.3 custom layer
  - build_sgan_model()                  — full dual-branch SGAN (Sections 3.2 & 3.4)
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input, GlobalAveragePooling2D, Dense, Dropout,
    Conv2D, BatchNormalization, Activation, Layer,
)
from tensorflow.keras.models import Model

from config import IMG_SHAPE, ATT_FILTERS, DENSE_UNITS, DROPOUT


# =============================================================================
# SECTION 3.1 — Frozen Grad-CAM backbone
# =============================================================================

def build_grad_cam_model(input_shape=IMG_SHAPE):
    """
    Build a frozen pretrained MobileNetV2 used ONLY for Grad-CAM generation.

    Returns:
        grad_cam_model : Full model (backbone + sigmoid head), frozen.
        last_conv_name : 'out_relu' — final conv layer of MobileNetV2.
    """
    backbone           = MobileNetV2(include_top=False, weights='imagenet',
                                     input_shape=input_shape)
    backbone.trainable = False

    x     = GlobalAveragePooling2D()(backbone.output)
    x     = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=backbone.input, outputs=x, name='grad_cam_model')

    return model, 'out_relu'


# =============================================================================
# SECTION 3.3 — Adaptive Attention Integration Block
# =============================================================================

class AdaptiveAttentionIntegrationBlock(Layer):
    """
    Adaptive Attention Integration Block (Section 3.3).

    Fn = Conv1×1(Fsm)                       [Eq. 7]
    Bn = Conv1×1(Bsm)                       [Eq. 7]
    In = Fn + Bn                             [Eq. 8]
    Ao = σ( Conv3×3( Conv1×1(In) ) )        [Eq. 9]
    On = Ao ⊙ (wf·Fsm + wb·Bsm)            [Eq. 10]
    """

    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.conv_fn       = Conv2D(self.filters, 1, padding='same',
                                    use_bias=False, name='conv_fn')
        self.conv_bn       = Conv2D(self.filters, 1, padding='same',
                                    use_bias=False, name='conv_bn')
        self.attn_conv_1x1 = Conv2D(self.filters, 1, padding='same',
                                    use_bias=False, name='attn_1x1')
        self.attn_conv_3x3 = Conv2D(self.filters, 3, padding='same',
                                    use_bias=False, name='attn_3x3')
        self.wf = self.add_weight(name='wf', shape=(1,),
                                  initializer='ones', trainable=True)
        self.wb = self.add_weight(name='wb', shape=(1,),
                                  initializer='ones', trainable=True)
        super().build(input_shape)

    def call(self, inputs, **kwargs):
        fsm, bsm = inputs
        fn      = self.conv_fn(fsm)
        bn      = self.conv_bn(bsm)
        in_feat = fn + bn
        attn    = self.attn_conv_1x1(in_feat)
        attn    = self.attn_conv_3x3(attn)
        ao      = tf.nn.sigmoid(attn)
        return ao * (self.wf * fsm + self.wb * bsm)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


# =============================================================================
# SECTIONS 3.2 & 3.4 — Full SGAN model
# =============================================================================

def build_sgan_model(input_shape=IMG_SHAPE,
                     att_filters=ATT_FILTERS,
                     fine_tune_backbone=False):
    """
    Build the full Saliency-Guided AttentionNet (SGAN).

    Args:
        input_shape        : Tuple (H, W, C). Default IMG_SHAPE.
        att_filters        : Number of filters in the attention block.
        fine_tune_backbone : If True, backbone weights are trainable.

    Returns:
        model : tf.keras.Model with inputs ['fg_input', 'bg_input'].
    """
    fg_input = Input(shape=input_shape, name='fg_input')
    bg_input = Input(shape=input_shape, name='bg_input')

    backbone           = MobileNetV2(include_top=False, weights='imagenet',
                                     input_shape=input_shape)
    backbone.trainable = fine_tune_backbone

    # Dual-branch feature extraction (Section 3.2)
    fg_n  = backbone(fg_input, training=fine_tune_backbone)
    bg_n  = backbone(bg_input, training=fine_tune_backbone)

    def branch_projection(x, prefix):
        x = Conv2D(att_filters, 1, padding='same', use_bias=False,
                   name=f'{prefix}_conv1x1')(x)
        x = BatchNormalization(name=f'{prefix}_bn')(x)
        x = Activation('relu',  name=f'{prefix}_relu')(x)
        return x

    fg_sm = branch_projection(fg_n, 'fg')
    bg_sm = branch_projection(bg_n, 'bg')

    # Adaptive attention integration (Section 3.3)
    on = AdaptiveAttentionIntegrationBlock(
        filters=att_filters, name='adaptive_attention'
    )([fg_sm, bg_sm])

    # Classification head (Section 3.4)
    x   = GlobalAveragePooling2D(name='gap')(on)
    x   = Dense(DENSE_UNITS, activation='relu', name='dense_512')(x)
    x   = BatchNormalization(name='cls_bn')(x)
    x   = Dropout(DROPOUT, name='dropout')(x)
    out = Dense(1, activation='sigmoid', name='output')(x)

    return Model(inputs=[fg_input, bg_input], outputs=out, name='SGAN')
