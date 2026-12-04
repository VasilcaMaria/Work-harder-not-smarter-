`timescale 1ns / 1ps
module seven_seg_vga (
    input  wire [10:0] pixel_x,
    input  wire [9:0]  pixel_y,
    input  wire [10:0] box_x,    
    input  wire [9:0]  box_y,    
    input  wire [3:0]  digit,    
    output wire        pixel_on
);
    wire in_box = (pixel_x >= box_x) && (pixel_x < box_x + 11'd40) &&
                  (pixel_y >= box_y) && (pixel_y < box_y + 10'd70);
    wire [10:0] dx = pixel_x - box_x;
    wire [9:0]  dy = pixel_y - box_y;
    
    wire seg_a = (dy < 10'd8);                              
    wire seg_b = (dx >= 11'd32) && (dy < 10'd35);           
    wire seg_c = (dx >= 11'd32) && (dy >= 10'd35);          
    wire seg_d = (dy >= 10'd62);                            
    wire seg_e = (dx < 11'd8)   && (dy >= 10'd35);          
    wire seg_f = (dx < 11'd8)   && (dy < 10'd35);           
    wire seg_g = (dy >= 10'd31) && (dy < 10'd39);           
    
    reg [6:0] segs;
    always @(*) begin
        case (digit)
            4'd0: segs = 7'b1111110;
            4'd1: segs = 7'b0110000;
            4'd2: segs = 7'b1101101;
            4'd3: segs = 7'b1111001;
            4'd4: segs = 7'b0110011;
            4'd5: segs = 7'b1011011;
            4'd6: segs = 7'b1011111;
            4'd7: segs = 7'b1110000;
            4'd8: segs = 7'b1111111;
            4'd9: segs = 7'b1111011;
            default: segs = 7'b0000000;
        endcase
    end
    assign pixel_on = in_box && (
        (segs[6] && seg_a) ||
        (segs[5] && seg_b) ||
        (segs[4] && seg_c) ||
        (segs[3] && seg_d) ||
        (segs[2] && seg_e) ||
        (segs[1] && seg_f) ||
        (segs[0] && seg_g)
    );
endmodule